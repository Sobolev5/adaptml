#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

#define AppName "AdaptML"
#define WebViewClient "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"

[Setup]
AppId={{8D5C6A0A-7E3C-4D5B-9D32-54D61E4C840A}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=AdaptML
DefaultDirName={localappdata}\Programs\AdaptML
DefaultGroupName=AdaptML
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=AdaptML-Setup-{#AppVersion}
SetupIconFile=..\assets\adaptml.ico
UninstallDisplayIcon={app}\AdaptML.exe
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
VersionInfoVersion={#AppVersion}.0
VersionInfoDescription=AdaptML self-contained installer
VersionInfoProductName=AdaptML

[Files]
Source: "..\dist\AdaptML\*"; DestDir: "{app}"; Excludes: "*.pyc"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\AdaptML"; Filename: "{app}\AdaptML.exe"; IconFilename: "{app}\AdaptML.exe"
Name: "{autodesktop}\AdaptML"; Filename: "{app}\AdaptML.exe"; IconFilename: "{app}\AdaptML.exe"

[Run]
Filename: "{app}\AdaptML.exe"; Description: "Launch AdaptML"; Flags: nowait postinstall skipifsilent

[Code]
function WebView2Installed: Boolean;
var
  Version: String;
begin
  Result := RegQueryStringValue(HKLM64,
    'SOFTWARE\Microsoft\EdgeUpdate\Clients\{#WebViewClient}', 'pv', Version) and (Version <> '');
  if not Result then
    Result := RegQueryStringValue(HKLM32,
      'SOFTWARE\Microsoft\EdgeUpdate\Clients\{#WebViewClient}', 'pv', Version) and (Version <> '');
  if not Result then
    Result := RegQueryStringValue(HKCU,
      'SOFTWARE\Microsoft\EdgeUpdate\Clients\{#WebViewClient}', 'pv', Version) and (Version <> '');
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
begin
  if (CurStep = ssPostInstall) and (not WebView2Installed) then
  begin
    Log('Installing Microsoft Edge WebView2 Runtime');
    if not Exec(ExpandConstant('{app}\redist\MicrosoftEdgeWebView2RuntimeInstallerX64.exe'),
      '/silent /install', '', SW_HIDE, ewWaitUntilTerminated, ResultCode) then
      RaiseException('Microsoft Edge WebView2 Runtime could not be started. AdaptML setup will stop.');
    if ResultCode <> 0 then
      RaiseException(Format('Microsoft Edge WebView2 Runtime installation failed with code %d.', [ResultCode]));
  end;
end;
