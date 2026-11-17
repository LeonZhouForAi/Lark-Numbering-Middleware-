param([string]$Package='output/package')
$ErrorActionPreference = 'Stop'
$manifest = Get-Content -LiteralPath (Join-Path $Package 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$rows = @(Get-Content -LiteralPath (Join-Path $Package 'cloud.json') -Raw -Encoding UTF8 | ConvertFrom-Json)
$readback = Join-Path $Package 'readback'
[void](New-Item -ItemType Directory -Path $readback -Force)
foreach ($row in $rows) {
    foreach ($token in @($row.original_token, $row.markdown_token)) {
        $result = lark-cli drive +permission-get-setting --token $token --type file --as user
        if ($LASTEXITCODE -ne 0) { throw 'Permission query failed' }
        $data = $result | ConvertFrom-Json
        if (-not $data.ok -or $data.data.permission_public.link_share_entity -ne 'tenant_readable' -or
            $data.data.permission_public.external_access_entity -ne 'closed') {
            throw 'Cloud scope does not match company-only readable policy'
        }
    }
    $item = $manifest.files | Where-Object {$_.source -eq $row.source}
    $target = Join-Path $readback ([IO.Path]::GetFileName($item.markdown))
    $result = lark-cli markdown +fetch --file-token $row.markdown_token --output $target --overwrite --as user
    if ($LASTEXITCODE -ne 0) { throw 'Markdown readback failed' }
    $data = $result | ConvertFrom-Json
    if (-not $data.ok) { throw 'Markdown readback not confirmed' }
    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLower() -ne $item.markdown_sha256) {
        throw 'Cloud Markdown differs from validated local text'
    }
    [pscustomobject]@{source=$row.source; readback='verified'; scope='tenant_readable'; external='closed'} | ConvertTo-Json -Compress
}
if ($rows.Count -ne $manifest.files.Count) { throw 'Cloud journal count does not match manifest' }
