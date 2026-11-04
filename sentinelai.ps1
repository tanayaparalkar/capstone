param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Arguments
)

if (-not (Test-Path "output")) {
    New-Item -ItemType Directory -Force -Path "output" | Out-Null
}

$envArg = @()
if (Test-Path ".env") {
    $envArg = @("--env-file", ".env")
}

docker run --rm `
  -v "${PWD}:/workspace:ro" `
  -v "${PWD}/output:/output" `
  @envArg `
  nitaanth11/sentinelai:latest $Arguments

