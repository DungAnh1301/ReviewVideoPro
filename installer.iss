#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif

[Setup]
AppId={{B4E8F1A2-7D3C-4E91-9A55-2F8C1D6E9B01}
AppName=ReviewVideo Pro
AppVersion={#MyAppVersion}
AppPublisher=ReviewVideo Pro
DefaultDirName={localappdata}\ReviewVideoPro
DefaultGroupName=ReviewVideo Pro
AllowNoIcons=yes
PrivilegesRequired=lowest
OutputDir=E:\reviewVideo\release_out
OutputBaseFilename=ReviewVideoPro_Setup
SetupIconFile=E:\reviewVideo\assets\app_icon.ico
UninstallDisplayIcon={app}\ReviewVideoPro.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut (ReviewVideo Pro)"; GroupDescription: "Additional icons:"

[Files]
Source: "E:\reviewVideo\temp\setup_stage\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\ReviewVideo Pro"; Filename: "{app}\ReviewVideoPro.exe"; IconFilename: "{app}\assets\app_icon.ico"
Name: "{group}\Uninstall ReviewVideo Pro"; Filename: "{uninstallexe}"
Name: "{autodesktop}\ReviewVideo Pro"; Filename: "{app}\ReviewVideoPro.exe"; IconFilename: "{app}\assets\app_icon.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\ReviewVideoPro.exe"; Description: "Launch ReviewVideo Pro"; Flags: nowait postinstall skipifsilent
