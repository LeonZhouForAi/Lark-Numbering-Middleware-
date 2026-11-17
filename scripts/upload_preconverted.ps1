param([string]$Package='output/package',
      [string]$WikiToken='Bjilwo5rziCGPxkuQKdcjEcUnPd')
$ErrorActionPreference = 'Stop'
$manifest = Get-Content -LiteralPath (Join-Path $Package 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$journalPath = Join-Path $Package 'cloud.json'
$journal = @()
if (Test-Path -LiteralPath $journalPath) {
    $journal = @(Get-Content -LiteralPath $journalPath -Raw -Encoding UTF8 | ConvertFrom-Json)
}
function Save-Journal {
    [IO.File]::WriteAllText([IO.Path]::GetFullPath($journalPath),
        (ConvertTo-Json -InputObject @($script:journal) -Depth 8), [Text.UTF8Encoding]::new($false))
}
foreach ($item in $manifest.files) {
    $originalPath = Join-Path (Join-Path $Package 'documents') $item.source
    $markdownPath = Join-Path $Package $item.markdown
    if ((Get-FileHash -LiteralPath $originalPath -Algorithm SHA256).Hash.ToLower() -ne $item.source_sha256 -or
        (Get-FileHash -LiteralPath $markdownPath -Algorithm SHA256).Hash.ToLower() -ne $item.markdown_sha256) {
        throw 'Local source/Markdown differs from the manifest; stop before upload'
    }
    $old = @($journal | Where-Object {$_.source -eq $item.source})
    if ($old.Count -gt 1) { throw 'Duplicate cloud journal entry' }
    if ($old.Count -eq 1) {
        $row = $old[0]
        if ($row.source_sha256 -ne $item.source_sha256 -or $row.markdown_sha256 -ne $item.markdown_sha256) {
            throw 'Existing cloud content changed; review overwrite targets before upload'
        }
    } else {
        $row = [pscustomobject]@{source=$item.source; source_sha256=$item.source_sha256;
            markdown_sha256=$item.markdown_sha256; original_token=''; markdown_token=''}
        $journal += $row
    }
    if (-not $row.original_token) {
        $path = Join-Path (Join-Path $Package 'documents') $item.source
        $result = lark-cli drive +upload --file $path --wiki-token $WikiToken --as user
        if ($LASTEXITCODE -ne 0) { throw 'Original upload failed; do not blindly retry' }
        $data = $result | ConvertFrom-Json
        if (-not $data.ok -or -not $data.data.file_token) { throw 'Original upload not confirmed' }
        $row.original_token = $data.data.file_token
        Save-Journal
    }
    if (-not $row.markdown_token) {
        $md = Join-Path $Package $item.markdown
        $name = [IO.Path]::GetFileNameWithoutExtension($item.source) + '_正文.md'
        $result = lark-cli markdown +create --file $md --name $name --wiki-token $WikiToken --as user
        if ($LASTEXITCODE -ne 0) { throw 'Markdown upload failed; do not blindly retry' }
        $data = $result | ConvertFrom-Json
        if (-not $data.ok -or -not $data.data.file_token) { throw 'Markdown upload not confirmed' }
        $row.markdown_token = $data.data.file_token
        Save-Journal
    }
    [pscustomobject]@{source=$row.source; original=$row.original_token; markdown=$row.markdown_token} | ConvertTo-Json -Compress
}
