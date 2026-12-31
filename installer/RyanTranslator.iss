; Inno Setup 6 installer for RyanTranslator
; Supports zero-UAC per-user install and silent in-place auto-updates.

#ifndef AppVersion
  #define AppVersion "2.2.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\RyanTranslator"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

[Setup]
AppId={{8B6E4A2D-5D9C-4E7A-9F31-2C6A1D8E4B70}
AppName=RyanTranslator
AppVersion={#AppVersion}
AppVerName=RyanTranslator v{#AppVersion}
AppPublisher=CallMeRyanYT
AppPublisherURL=https://github.com/CallMeRyanYT/RyanTranslator
AppSupportURL=https://github.com/CallMeRyanYT/RyanTranslator/issues
AppUpdatesURL=https://github.com/CallMeRyanYT/RyanTranslator/releases
DefaultDirName={autopf}\RyanTranslator
DefaultGroupName=RyanTranslator
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename=RyanTranslator-v{#AppVersion}-Setup
SetupIconFile=..\assets\RyanTranslator.ico
UninstallDisplayIcon={app}\RyanTranslator.exe
UninstallDisplayName=RyanTranslator
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
AppMutex=RyanTranslator-SingleInstance
CloseApplications=force
CloseApplicationsFilter=RyanTranslator.exe
RestartApplications=no
MinVersion=10.0.19041

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "startup"; Description: "Launch RyanTranslator automatically when Windows starts"; GroupDescription: "Startup"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\RyanTranslator"; Filename: "{app}\RyanTranslator.exe"
Name: "{autodesktop}\RyanTranslator"; Filename: "{app}\RyanTranslator.exe"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "RyanTranslator"; ValueData: """{app}\RyanTranslator.exe"""; Flags: uninsdeletevalue; Tasks: startup

[Run]
Filename: "{app}\RyanTranslator.exe"; Description: "Launch RyanTranslator"; Flags: nowait postinstall skipifsilent
Filename: "{app}\RyanTranslator.exe"; Flags: nowait postinstall skipifnotsilent
