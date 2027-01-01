"""Exercise V1 queue entry points against the migrated API router, without live HTTP."""

import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import requests

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import app_gui as app
from core import cancel_manager
from core.batch_queue import JobQueue
from review_engine import ai_preflight as preflight
from review_engine import llm_client


def api_row(identity, model, *, url="https://relay.test/v1", provider="custom", key="fake-key"):
    return dict(id=identity, name=identity, model=model, url=url, provider=provider, api=key)


def api_response(status=200, code=""):
    response = requests.Response()
    response.status_code = status
    response.headers["Content-Type"] = "application/json"
    body = {"error": {"code": code}} if code else {"choices": [{"message": {"content": "OK"}}]}
    response._content = json.dumps(body).encode()
    response._content_consumed = True
    return response


class V1AIWorkerTests(unittest.TestCase):
    def setUp(self):
        cancel_manager.reset_cancel()
        self.addCleanup(cancel_manager.reset_cancel)
        preflight.clear_cache()
        self.addCleanup(preflight.clear_cache)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = dict(
            ai_backend="codex", codex_provider="custom", ai_fallback_mode="strict",
            api_pool_selected_id="chosen",
            api_pool_records=[api_row("other", "other-model"), api_row("chosen", "current-model")],
        )
        for module, name in ((app, "load_config"), (llm_client, "load_config"), (preflight, "_load_cfg")):
            self.enterContext(patch.object(module, name, side_effect=lambda: copy.deepcopy(self.cfg)))
        self.enterContext(patch.dict(os.environ, {"AGY_MODEL": "old-model-from-previous-job"}))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("Live HTTP blocked")))
        self.post = self.enterContext(patch("requests.post", side_effect=lambda *args, **kwargs: api_response()))
        self.enterContext(patch.object(llm_client, "_retry_pause"))
        self.agy = self.enterContext(patch.object(llm_client.LLMClient, "_call_agy_direct",
                                               side_effect=AssertionError("AGY must not run")))
        self.probe_agy = self.enterContext(patch.object(preflight, "_probe_agy",
                                                     side_effect=AssertionError("AGY must not be probed")))
        self.factory = self.enterContext(patch.object(app, "ReviewPipeline", side_effect=self.new_pipeline))
        self.pipelines = []
        self.during_render = None

    def new_pipeline(self, ai_backend):
        client = llm_client.LLMClient(backend=ai_backend, allow_hot_switch=True)
        pipe = SimpleNamespace(llm=client)

        def render(**kwargs):
            answer = client.ask_text("system", "the current video", job_dir=str(self.folder))
            if self.during_render:
                self.during_render(client)
            return dict(title="Original source title", output_mp4=str(self.folder / "result.mp4"),
                        tiktok_caption="Original source title #tag", hashtags=["#tag"], answer=answer)

        for method in ("run_full", "run_multi_source_full", "run_condense_full",
                       "run_condense_multi", "run_documentary_full"):
            setattr(pipe, method, Mock(side_effect=render))
        self.pipelines.append(pipe)
        return pipe

    def queue_job(self, queue, mode="review", *, multiple=False):
        return queue.add(dict(source="offline-source",
                              sources=["offline-source", "second-source"] if multiple else ["offline-source"],
                              config_snapshot=dict(ai_backend="agy", agy_preferred_model="obsolete-model",
                                                   work_mode=mode, duration_percent=32, country_locale="fr-FR",
                                                   auto_voice_by_ai=False)))

    def run_queue(self, queue):
        worker = app.PipelineWorker(queue_obj=queue)
        results, errors, finished = [], [], []
        worker.job_done.connect(results.append)
        worker.job_error.connect(errors.append)
        worker.queue_finished.connect(lambda done, failed: finished.append((done, failed)))
        worker.run()
        return results, errors, finished

    def test_old_snapshots_use_current_api_through_every_existing_worker_mode(self):
        modes = [("review", False, "run_full"), ("review", True, "run_multi_source_full"),
                 ("condense", False, "run_condense_full"), ("condense", True, "run_condense_multi"),
                 ("documentary", False, "run_documentary_full")]
        for index, (mode, multiple, method) in enumerate(modes):
            with self.subTest(mode=mode, multiple=multiple):
                queue = JobQueue(str(self.folder / f"queue-{index}.json"))
                job = self.queue_job(queue, mode, multiple=multiple)
                self.post.reset_mock()
                results, errors, finished = self.run_queue(queue)
                self.assertEqual(errors, [])
                self.assertEqual(finished, [(1, 0)])
                self.assertEqual(queue.get(job["id"])["status"], "done")
                self.assertEqual(results[0]["answer"], "OK")
                self.factory.assert_called_with(ai_backend="codex")
                pipeline = self.pipelines[-1]
                selected = pipeline.llm._route_session
                self.assertEqual(selected.routes, {"text": "pool:chosen", "vision": "pool:chosen"})
                getattr(pipeline, method).assert_called_once()
                self.assertEqual(getattr(pipeline, method).call_args.kwargs["country_locale"], "fr-FR")
                self.assertNotIn("AGY_MODEL", os.environ)
                self.assertGreaterEqual(self.post.call_count, 3)
                for call in self.post.call_args_list:
                    self.assertEqual(call.args[0], "https://relay.test/v1/chat/completions")
                    self.assertEqual(call.kwargs["json"]["model"], "current-model")
                    self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer fake-key")
        self.agy.assert_not_called()
        self.probe_agy.assert_not_called()

    def test_strict_xingchi_tries_working_sibling_then_preferred_model_again_next_job(self):
        sol = api_row("sol", "gpt-6.2-sol", url="https://api.xingchiapi.com/v1", provider="xingchi")
        astra = dict(sol, id="astra", name="astra", model="gpt-6.3-astra")
        self.cfg.update(codex_provider="xingchi", api_pool_selected_id="sol", api_pool_records=[sol, astra])
        queue = JobQueue(str(self.folder / "queue.json"))
        first = self.queue_job(queue)
        second = self.queue_job(queue)
        self.post.side_effect = [api_response(404, "model_not_found"), api_response(), api_response(),
                                 api_response(), api_response(), api_response(), api_response()]
        results, errors, finished = self.run_queue(queue)
        self.assertEqual(errors, [])
        self.assertEqual(finished, [(2, 0)])
        self.assertEqual(len(results), 2)
        self.assertEqual([queue.get(job["id"])["status"] for job in (first, second)], ["done", "done"])
        models = [call.kwargs["json"]["model"] for call in self.post.call_args_list]
        self.assertEqual(models, ["gpt-6.3-astra"] + ["gpt-6.2-sol"] * 3 + ["gpt-6.3-astra"] * 3)
        self.assertEqual(self.cfg["api_pool_selected_id"], "sol")
        self.agy.assert_not_called()

    def test_live_selection_change_is_used_on_the_next_request_of_the_running_job(self):
        self.cfg["api_pool_records"] = [api_row("chosen", "first-model"),
                                          api_row("second", "second-model", url="https://next.test/v1", key="second-key")]

        def change_selection(client):
            self.cfg["api_pool_selected_id"] = "second"
            self.assertEqual(client.ask_text("system", "continue this video", job_dir=str(self.folder)), "OK")

        self.during_render = change_selection
        queue = JobQueue(str(self.folder / "queue.json"))
        self.queue_job(queue)
        _results, errors, finished = self.run_queue(queue)
        self.assertEqual(errors, [])
        self.assertEqual(finished, [(1, 0)])
        last = self.post.call_args_list[-1]
        self.assertEqual(last.args[0], "https://next.test/v1/chat/completions")
        self.assertEqual(last.kwargs["json"]["model"], "second-model")
        self.assertEqual(last.kwargs["headers"]["Authorization"], "Bearer second-key")
        self.assertEqual(self.pipelines[0].llm._route_session.primary, "pool:second")

    def test_preflight_failure_marks_job_failed_before_any_render_or_download_method(self):
        self.post.side_effect = lambda *args, **kwargs: api_response(401, "invalid_api_key")
        queue = JobQueue(str(self.folder / "queue.json"))
        job = self.queue_job(queue)
        results, errors, finished = self.run_queue(queue)
        self.assertEqual(results, [])
        self.assertEqual(finished, [(0, 1)])
        self.assertEqual(queue.get(job["id"])["status"], "failed")
        self.assertIn("AI Preflight", errors[0])
        for method in ("run_full", "run_multi_source_full", "run_condense_full",
                       "run_condense_multi", "run_documentary_full"):
            getattr(self.pipelines[0], method).assert_not_called()


if __name__ == "__main__":
    unittest.main()
