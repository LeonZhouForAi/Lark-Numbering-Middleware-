param([Parameter(Mandatory=$true)][string]$Source,
      [Parameter(Mandatory=$true)][string]$Destination)
$ErrorActionPreference = 'Stop'
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$destinationPath = [IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath $destinationPath) { throw 'Destination already exists' }
$before = (Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash
$word = New-Object -ComObject Word.Application
$document = $null
try {
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3
    $document = $word.Documents.Open($sourcePath, $false, $true, $false)
    $document.SaveAs2($destinationPath, 16)
} finally {
    if ($null -ne $document) {
        try { $document.Close(0) } catch { Write-Warning 'Word close returned a COM error; validate the exported file separately.' }
    }
    try { $word.Quit() } catch { Write-Warning 'Word had already exited; validate the exported file separately.' }
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($word)
}
if ((Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash -ne $before) {
    throw 'Source content unexpectedly changed'
}
Get-Item -LiteralPath $destinationPath | Select-Object Name, Length
