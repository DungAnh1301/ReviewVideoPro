#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <shellapi.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

#define PATH_CAP 32768
#define MAX_CANDIDATES 128

static wchar_t project_root[PATH_CAP];
static wchar_t *python_candidates[MAX_CANDIDATES];
static size_t candidate_count;

static int file_exists(const wchar_t *path) {
    DWORD attributes = GetFileAttributesW(path);
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY);
}

static int join_path(wchar_t *result, size_t capacity, const wchar_t *parent, const wchar_t *child) {
    if (!parent[0] || wcslen(parent) + wcslen(child) + 2 > capacity) return 0;
    wcscpy(result, parent);
    if (result[wcslen(result) - 1] != L'\\') wcscat(result, L"\\");
    wcscat(result, child);
    return 1;
}

static HANDLE open_log(void) {
    wchar_t directory[PATH_CAP];
    wchar_t filename[PATH_CAP];
    SECURITY_ATTRIBUTES security = {sizeof(security), NULL, TRUE};
    if (!join_path(directory, PATH_CAP, project_root, L"logs")) return INVALID_HANDLE_VALUE;
    CreateDirectoryW(directory, NULL);
    if (!join_path(filename, PATH_CAP, directory, L"launcher.log")) return INVALID_HANDLE_VALUE;
    return CreateFileW(filename, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
                       &security, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
}

static void log_message(const wchar_t *format, ...) {
    wchar_t message[PATH_CAP + 256];
    wchar_t line[PATH_CAP + 320];
    SYSTEMTIME now;
    DWORD written;
    va_list arguments;
    HANDLE handle = open_log();
    if (handle == INVALID_HANDLE_VALUE) return;
    va_start(arguments, format);
    int length = vswprintf(message, PATH_CAP + 256, format, arguments);
    va_end(arguments);
    if (length >= 0) {
        GetLocalTime(&now);
        swprintf(line, PATH_CAP + 320, L"[%04u-%02u-%02u %02u:%02u:%02u] %ls\r\n",
                 now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond, message);
        int bytes = WideCharToMultiByte(CP_UTF8, 0, line, -1, NULL, 0, NULL, NULL);
        char *utf8 = malloc((size_t)bytes);
        if (utf8) {
            WideCharToMultiByte(CP_UTF8, 0, line, -1, utf8, bytes, NULL, NULL);
            WriteFile(handle, utf8, (DWORD)(bytes - 1), &written, NULL);
            free(utf8);
        }
    }
    CloseHandle(handle);
}

static int is_store_alias(const wchar_t *path) {
    const wchar_t *marker = L"\\Microsoft\\WindowsApps\\";
    size_t length = wcslen(marker);
    for (const wchar_t *cursor = path; *cursor; cursor++) {
        if (_wcsnicmp(cursor, marker, length) == 0) return 1;
    }
    return 0;
}

static void add_python(const wchar_t *filename) {
    wchar_t absolute[PATH_CAP];
    if (!filename || !filename[0] || candidate_count >= MAX_CANDIDATES) return;
    DWORD length = GetFullPathNameW(filename, PATH_CAP, absolute, NULL);
    if (!length || length >= PATH_CAP || is_store_alias(absolute) || !file_exists(absolute)) return;
    for (size_t index = 0; index < candidate_count; index++) {
        if (_wcsicmp(python_candidates[index], absolute) == 0) return;
    }
    wchar_t *copy = malloc((wcslen(absolute) + 1) * sizeof(wchar_t));
    if (copy) {
        wcscpy(copy, absolute);
        python_candidates[candidate_count++] = copy;
    }
}

static void add_python_directory(const wchar_t *directory) {
    wchar_t filename[PATH_CAP];
    if (join_path(filename, PATH_CAP, directory, L"python.exe")) add_python(filename);
}

static void find_path_pythons(void) {
    DWORD capacity = GetEnvironmentVariableW(L"PATH", NULL, 0);
    if (!capacity) return;
    wchar_t *value = calloc(capacity, sizeof(wchar_t));
    if (!value) return;
    if (GetEnvironmentVariableW(L"PATH", value, capacity) < capacity) {
        wchar_t *start = value;
        for (wchar_t *cursor = value; ; cursor++) {
            if (*cursor == L';' || !*cursor) {
                int finished = !*cursor;
                *cursor = 0;
                if (*start == L'"') start++;
                size_t length = wcslen(start);
                if (length && start[length - 1] == L'"') start[length - 1] = 0;
                if (*start) add_python_directory(start);
                if (finished) break;
                start = cursor + 1;
            }
        }
    }
    free(value);
}

static int registry_string(HKEY key, const wchar_t *name, wchar_t *result) {
    wchar_t value[PATH_CAP];
    DWORD type;
    DWORD size = sizeof(value) - sizeof(wchar_t);
    if (RegQueryValueExW(key, name, NULL, &type, (BYTE *)value, &size) != ERROR_SUCCESS) return 0;
    if (type != REG_SZ && type != REG_EXPAND_SZ) return 0;
    value[size / sizeof(wchar_t)] = 0;
    if (type == REG_EXPAND_SZ) {
        DWORD length = ExpandEnvironmentStringsW(value, result, PATH_CAP);
        return length > 0 && length <= PATH_CAP;
    }
    wcscpy(result, value);
    return 1;
}

static void find_registry_pythons(HKEY hive, REGSAM view) {
    HKEY versions;
    if (RegOpenKeyExW(hive, L"Software\\Python\\PythonCore", 0, KEY_READ | view, &versions) != ERROR_SUCCESS) return;
    for (DWORD index = 0; ; index++) {
        wchar_t version[256];
        wchar_t install_key[300];
        wchar_t value[PATH_CAP];
        DWORD length = 256;
        HKEY install;
        LONG status = RegEnumKeyExW(versions, index, version, &length, NULL, NULL, NULL, NULL);
        if (status == ERROR_NO_MORE_ITEMS) break;
        if (status != ERROR_SUCCESS) continue;
        swprintf(install_key, 300, L"%ls\\InstallPath", version);
        if (RegOpenKeyExW(versions, install_key, 0, KEY_READ | view, &install) != ERROR_SUCCESS) continue;
        if (registry_string(install, L"ExecutablePath", value)) add_python(value);
        if (registry_string(install, NULL, value)) add_python_directory(value);
        RegCloseKey(install);
    }
    RegCloseKey(versions);
}

static void find_local_pythons(const wchar_t *relative_directory) {
    wchar_t local_appdata[PATH_CAP];
    wchar_t directory[PATH_CAP];
    wchar_t pattern[PATH_CAP];
    WIN32_FIND_DATAW found;
    DWORD length = GetEnvironmentVariableW(L"LOCALAPPDATA", local_appdata, PATH_CAP);
    if (!length || length >= PATH_CAP || !join_path(directory, PATH_CAP, local_appdata, relative_directory)) return;
    if (!join_path(pattern, PATH_CAP, directory, L"*")) return;
    HANDLE search = FindFirstFileW(pattern, &found);
    if (search == INVALID_HANDLE_VALUE) return;
    do {
        if ((found.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && found.cFileName[0] != L'.') {
            wchar_t candidate[PATH_CAP];
            if (join_path(candidate, PATH_CAP, directory, found.cFileName)) add_python_directory(candidate);
        }
    } while (FindNextFileW(search, &found));
    FindClose(search);
}

static void configure_environment(void) {
    wchar_t local_appdata[PATH_CAP] = L"";
    wchar_t user_profile[PATH_CAP] = L"";
    wchar_t appdata[PATH_CAP] = L"";
    GetEnvironmentVariableW(L"LOCALAPPDATA", local_appdata, PATH_CAP);
    GetEnvironmentVariableW(L"USERPROFILE", user_profile, PATH_CAP);
    GetEnvironmentVariableW(L"APPDATA", appdata, PATH_CAP);
    DWORD old_capacity = GetEnvironmentVariableW(L"PATH", NULL, 0);
    size_t capacity = wcslen(project_root) + wcslen(local_appdata) + wcslen(user_profile) +
                      wcslen(appdata) + old_capacity + 256;
    wchar_t *value = calloc(capacity, sizeof(wchar_t));
    wchar_t *old_path = calloc(old_capacity + 1, sizeof(wchar_t));
    if (value && old_path) {
        if (old_capacity) GetEnvironmentVariableW(L"PATH", old_path, old_capacity);
        swprintf(value, capacity, L"%ls\\bin;%ls\\Microsoft\\WinGet\\Links;%ls\\.deno\\bin;"
                 L"C:\\Program Files\\nodejs;%ls\\npm;%ls",
                 project_root, local_appdata, user_profile, appdata, old_path);
        SetEnvironmentVariableW(L"PATH", value);
    }
    free(value);
    free(old_path);
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
}

static int probe_python(const wchar_t *python) {
    wchar_t command[PATH_CAP + 192];
    SECURITY_ATTRIBUTES security = {sizeof(security), NULL, TRUE};
    HANDLE null_handle = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                     &security, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE log_handle = open_log();
    STARTUPINFOW startup = {0};
    PROCESS_INFORMATION process = {0};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    startup.wShowWindow = SW_HIDE;
    startup.hStdInput = null_handle;
    startup.hStdOutput = null_handle;
    startup.hStdError = log_handle == INVALID_HANDLE_VALUE ? null_handle : log_handle;
    swprintf(command, PATH_CAP + 192, L"\"%ls\" -c \"import sys; assert sys.version_info >= (3, 10); from PySide6 import QtWidgets\"", python);
    BOOL started = CreateProcessW(python, command, NULL, NULL, TRUE, CREATE_NO_WINDOW,
                                  NULL, project_root, &startup, &process);
    DWORD error = GetLastError();
    if (null_handle != INVALID_HANDLE_VALUE) CloseHandle(null_handle);
    if (log_handle != INVALID_HANDLE_VALUE) CloseHandle(log_handle);
    if (!started) {
        log_message(L"Python probe could not start: %ls (Windows error %lu)", python, error);
        return 0;
    }
    DWORD waited = WaitForSingleObject(process.hProcess, 8000);
    DWORD exit_code = 1;
    if (waited == WAIT_OBJECT_0) {
        GetExitCodeProcess(process.hProcess, &exit_code);
    } else {
        TerminateProcess(process.hProcess, 1);
        WaitForSingleObject(process.hProcess, 1000);
        log_message(L"Python probe timed out: %ls", python);
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    if (exit_code != 0) log_message(L"Python probe failed: %ls (exit 0x%08lx)", python, exit_code);
    return exit_code == 0;
}

static int launch_app(const wchar_t *python) {
    wchar_t script[PATH_CAP];
    wchar_t command[PATH_CAP * 2 + 16];
    SECURITY_ATTRIBUTES security = {sizeof(security), NULL, TRUE};
    HANDLE null_handle = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                     &security, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE log_handle = open_log();
    STARTUPINFOW startup = {0};
    PROCESS_INFORMATION process = {0};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    startup.wShowWindow = SW_HIDE;
    startup.hStdInput = null_handle;
    startup.hStdOutput = log_handle == INVALID_HANDLE_VALUE ? null_handle : log_handle;
    startup.hStdError = startup.hStdOutput;
    join_path(script, PATH_CAP, project_root, L"app_gui.py");
    swprintf(command, PATH_CAP * 2 + 16, L"\"%ls\" \"%ls\"", python, script);
    log_message(L"Starting ReviewVideo Pro with %ls", python);
    BOOL started = CreateProcessW(python, command, NULL, NULL, TRUE, CREATE_NO_WINDOW,
                                  NULL, project_root, &startup, &process);
    DWORD error = GetLastError();
    if (null_handle != INVALID_HANDLE_VALUE) CloseHandle(null_handle);
    if (log_handle != INVALID_HANDLE_VALUE) CloseHandle(log_handle);
    if (!started) {
        log_message(L"Application process could not start (Windows error %lu)", error);
        return 0;
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return 1;
}

static int offer_setup(void) {
    wchar_t installer[PATH_CAP];
    join_path(installer, PATH_CAP, project_root, L"CAI_DAT_MAY_MOI.bat");
    if (file_exists(installer)) {
        int answer = MessageBoxW(NULL,
            L"Máy chưa có môi trường Python / PySide6 hoạt động cho ReviewVideo Pro.\n\n"
            L"Bấm Yes để chạy CAI_DAT_MAY_MOI.bat và cài môi trường cho máy này.\n"
            L"Chi tiết kiểm tra được lưu trong logs\\launcher.log.",
            L"ReviewVideo Pro — Cài đặt môi trường", MB_YESNO | MB_ICONQUESTION);
        if (answer != IDYES) return 0;
        HINSTANCE result = ShellExecuteW(NULL, L"open", installer, NULL, project_root, SW_SHOWNORMAL);
        if ((intptr_t)result > 32) return 0;
        log_message(L"Installer could not start (ShellExecute code %lld)", (long long)(intptr_t)result);
    }
    MessageBoxW(NULL, L"Hãy chạy CAI_DAT_MAY_MOI.bat trong thư mục tool để cài Python và thư viện.\n"
                L"Chi tiết lỗi được lưu trong logs\\launcher.log.", L"ReviewVideo Pro", MB_OK | MB_ICONERROR);
    return 1;
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, wchar_t *command_line, int show) {
    (void)instance;
    (void)previous;
    (void)command_line;
    (void)show;
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    DWORD length = GetModuleFileNameW(NULL, project_root, PATH_CAP);
    if (!length || length >= PATH_CAP) return 1;
    wchar_t *separator = wcsrchr(project_root, L'\\');
    if (!separator) return 1;
    if (separator == project_root + 2 && project_root[1] == L':') {
        separator[1] = 0;
    } else {
        *separator = 0;
    }
    wchar_t path[PATH_CAP];
    if (!join_path(path, PATH_CAP, project_root, L"app_gui.py") || !file_exists(path)) {
        MessageBoxW(NULL, L"Không tìm thấy app_gui.py cạnh ReviewVideoPro.exe.\n"
                    L"Hãy giải nén đầy đủ bộ tool vào cùng một thư mục.",
                    L"ReviewVideo Pro", MB_OK | MB_ICONERROR);
        return 1;
    }
    if (join_path(path, PATH_CAP, project_root, L"runtime\\venv\\Scripts")) add_python_directory(path);
    if (join_path(path, PATH_CAP, project_root, L"runtime\\python")) add_python_directory(path);
    find_path_pythons();
    find_registry_pythons(HKEY_CURRENT_USER, KEY_WOW64_64KEY);
    find_registry_pythons(HKEY_LOCAL_MACHINE, KEY_WOW64_64KEY);
    find_registry_pythons(HKEY_CURRENT_USER, KEY_WOW64_32KEY);
    find_registry_pythons(HKEY_LOCAL_MACHINE, KEY_WOW64_32KEY);
    find_local_pythons(L"Programs\\Python");
    find_local_pythons(L"Python");
    configure_environment();
    int result = 1;
    for (size_t index = 0; index < candidate_count; index++) {
        if (probe_python(python_candidates[index]) && launch_app(python_candidates[index])) {
            result = 0;
            break;
        }
    }
    for (size_t index = 0; index < candidate_count; index++) free(python_candidates[index]);
    if (result != 0) result = offer_setup();
    return result;
}
