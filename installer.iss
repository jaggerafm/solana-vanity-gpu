; Inno Setup script - built by build.py (ISCC installer.iss)
#ifndef AppVersion
  #define AppVersion "2.0.0"
#endif
#ifndef Out
  #define Out "dist"
#endif
#define AppName "Solana Vanity Address Generator"

[Setup]
AppId={{8C1B6C0E-5B0B-4A53-9E0C-6C7E1B2F4D11}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=jaggerafm
AppPublisherURL=https://github.com/jaggerafm/solana-vanity-gpu
DefaultDirName={autopf}\Solana Vanity
DisableProgramGroupPage=yes
; per-user install, no administrator rights needed
PrivilegesRequired=lowest
OutputDir={#Out}
OutputBaseFilename=SolanaVanitySetup-{#AppVersion}
SetupIconFile=solicon.ico
UninstallDisplayIcon={app}\Solana.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#Out}\app\Solana\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\Solana.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\Solana.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Solana.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; lookup-table cache and log file
Type: filesandordirs; Name: "{localappdata}\SolanaVanity"
