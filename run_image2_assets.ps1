$ErrorActionPreference = "Stop"

$python = "C:\Users\wonderful\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$imageGen = "C:\Users\wonderful\.codex\skills\.system\imagegen\scripts\image_gen.py"
$promptFile = "tmp\imagegen\aiseeing_ppt_prompts.jsonl"
$outDir = "output\imagegen\aiseeing_ppt"

if (-not $env:OPENAI_API_KEY) {
  Write-Host "OPENAI_API_KEY is not set. Set it in this PowerShell session first:" -ForegroundColor Yellow
  Write-Host '$env:OPENAI_API_KEY="sk-..."' -ForegroundColor Cyan
  exit 1
}

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

& $python $imageGen generate-batch `
  --input $promptFile `
  --out-dir $outDir `
  --model gpt-image-2 `
  --size 2048x1152 `
  --quality high `
  --concurrency 3 `
  --fail-fast `
  --force

Write-Host "Generated AIseeing image2 assets in $outDir" -ForegroundColor Green
