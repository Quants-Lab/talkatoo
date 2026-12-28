$ErrorActionPreference = 'Stop'

function Get-TalkatooFile {
    param([string]$Url, [string]$RelativePath, [string]$ExpectedHash)
    $path = Join-Path $PSScriptRoot $RelativePath
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $path) | Out-Null
    if (Test-Path -LiteralPath $path) {
        if ((Get-FileHash -LiteralPath $path).Hash -eq $ExpectedHash) {
            Write-Output "Verified $RelativePath"
            return
        }
        throw "Existing file $path failed verification. Move it aside before retrying."
    }
    $partial = "$path.part"
    Write-Output "Downloading $RelativePath"
    curl.exe --fail --silent --show-error --location --retry 3 --connect-timeout 20 --continue-at - --output $partial $Url
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $RelativePath" }
    if ((Get-FileHash -LiteralPath $partial).Hash -ne $ExpectedHash) {
        throw "Hash mismatch. Move $partial aside and retry."
    }
    Move-Item -LiteralPath $partial -Destination $path
    Write-Output "Verified $RelativePath"
}

$caramel = 'https://huggingface.co/naklecha/caramel-1/resolve/3b1fa6db2750654c22229be81e068ffd2dbaa13c'
$mimi = 'https://huggingface.co/kyutai/moshiko-pytorch-bf16/resolve/2bfc9ae6e89079a5cc7ed2a68436010d91a3d289'
Get-TalkatooFile "$caramel/config.json" 'models/caramel-1/config.json' '7c5c6708b2e87e4396d46848edc607be178ac95c4ef32a6b527ea328759ec25e'
Get-TalkatooFile "$caramel/model.safetensors" 'models/caramel-1/model.safetensors' '679d86592a72972a462f96dab94c0766d0d84b1b990f7e38985819a7fcb30e92'
Get-TalkatooFile "$mimi/tokenizer-e351c8d8-checkpoint125.safetensors" 'models/mimi/tokenizer.safetensors' '09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50'
