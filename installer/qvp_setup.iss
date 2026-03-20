; ============================================================
; Quran Video Pipeline -- Inno Setup Script
; ============================================================
; Requires Inno Setup 6.0+ (https://jrsoftware.org/issetup.php)
;
; Build with:
;   iscc installer\qvp_setup.iss
;
; Or via the build script:
;   python installer\build.py
; ============================================================

#define MyAppName "Quran Video Pipeline"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "QVP"
#define MyAppURL "https://github.com/mudasirkk/quran-video-pipeline"
#define MyAppExeName "pythonw.exe"

[Setup]
AppId={{7A2F8B4C-E5D1-4F3A-9C6E-8B7D2A1F5E4C}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
DefaultDirName={localappdata}\QVP
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=..\build_output\dist
OutputBaseFilename=QVP_Setup_v{#MyAppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
PrivilegesRequired=lowest
WizardStyle=modern
WizardSizePercent=120
SetupLogging=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

; Disk space estimate (installed size before first-run downloads)
ExtraDiskSpaceRequired=52428800

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
; --- Python embeddable distribution ---
Source: "..\build_output\staging\python\*"; DestDir: "{app}\python"; Flags: ignoreversion recursesubdirs createallsubdirs

; --- Application files ---
Source: "..\build_output\staging\app\launcher\*"; DestDir: "{app}\app\launcher"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\build_output\staging\app\vendor\*"; DestDir: "{app}\app\vendor"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\build_output\staging\app\pipeline\*"; DestDir: "{app}\app\pipeline"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\build_output\staging\app\fonts\*"; DestDir: "{app}\app\fonts"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\build_output\staging\app\requirements_runtime.txt"; DestDir: "{app}\app"; Flags: ignoreversion

[Dirs]
; Create empty directories for runtime data
Name: "{app}\data"
Name: "{app}\data\quran"
Name: "{app}\data\models"
Name: "{app}\data\ffmpeg"
Name: "{app}\projects"
Name: "{app}\logs"

[Icons]
; Start Menu shortcut
Name: "{group}\{#MyAppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\launcher\qvp_launcher.pyw"""; WorkingDir: "{app}"; Comment: "Launch Quran Video Pipeline"

; Start Menu uninstall shortcut
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"

; Desktop shortcut (optional task)
Name: "{commondesktop}\{#MyAppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\launcher\qvp_launcher.pyw"""; WorkingDir: "{app}"; Tasks: desktopicon; Comment: "Launch Quran Video Pipeline"

[Run]
; Post-install launch option
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\launcher\qvp_launcher.pyw"""; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Clean up runtime data on uninstall
Type: filesandordirs; Name: "{app}\data"
Type: filesandordirs; Name: "{app}\logs"
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\python"

[Messages]
WelcomeLabel2=This will install [name/ver] on your computer.%n%nThe installer is small (~35 MB). On first launch, a setup wizard will download AI models and tools (~400 MB - 1.5 GB depending on your GPU).%n%nNo administrator privileges are required.

[Code]
// Check available disk space before installation
function InitializeSetup(): Boolean;
var
  FreeMB, TotalMB: Cardinal;
begin
  Result := True;
  // Warn if less than 2 GB free (installer itself needs ~50 MB, first-run needs more)
  if GetSpaceOnDisk(ExpandConstant('{localappdata}'), True, FreeMB, TotalMB) and (FreeMB < 2048) then begin
    if MsgBox(
      'Your disk has less than 2 GB free. ' +
      'The full installation (including AI models) needs approximately 2-3 GB.' + #13#10#13#10 +
      'Continue anyway?',
      mbConfirmation, MB_YESNO
    ) = IDNO then
      Result := False;
  end;
end;
