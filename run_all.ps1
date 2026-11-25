<#
  run_all.ps1 -- methodology pipeline "Remembering to Act" (Windows / PowerShell)
  Run from the methodology folder.

  Phase 1 (LLM screening):           .\run_all.ps1 -Phase 1
     -> then fill by hand ..\results\screening\conflicts_for_human.csv and
        ..\results\screening\human_validation_sample.csv (column human_decision: include/exclude)
  Phase 2 (coding + figures):        .\run_all.ps1 -Phase 2
  Conflict tie-break with a 3rd LLM: .\run_all.ps1 -Tiebreak     (XAI_API_KEY in ..\.env)
     -> then blindly validate ..\results\screening\tiebreak_validation_sample.csv (~60)
  Kappa, human rater vs 3rd LLM:     .\run_all.ps1 -TiebreakKappa
  Coding-cost trial:                 .\run_all.ps1 -TestCost      (codes with the cheap models the
                                     same ~20 papers already coded with the reference models,
                                     projects cost, and compares cheap vs reference)
  Comparison only:                   .\run_all.ps1 -CodeCompare
  Dry run without keys (fake LLM):   .\run_all.ps1 -Mock
  Redo the search (changes the counts; default is the frozen 21-Nov-2026 search): -RerunSearch
  Keys are read from ..\.env (workspace root) or .\.env, via python-dotenv.
#>
param(
  [ValidateSet("1", "2")][string]$Phase = "1",
  [switch]$RerunSearch,
  [switch]$Mock,
  [switch]$Tiebreak,
  [switch]$TiebreakKappa,
  [switch]$TestCost,
  [switch]$CodeCompare,
  [switch]$Yes            # do not ask for confirmation before spending on APIs
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"   # avoid encoding errors in the Windows console
Set-Location $PSScriptRoot
$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
if ($env:RESULTS_DIR -and $env:RESULTS_DIR.Trim()) {
  $Results = $env:RESULTS_DIR.Trim()
} else {
  $Results = Join-Path (Split-Path $PSScriptRoot -Parent) "results"
}
$ScreenOut = Join-Path $Results "screening"
$SearchOut = Join-Path $Results "search"

function Run($argsList) {
  Write-Host ">> python $argsList" -ForegroundColor Cyan
  & $py @argsList
  if ($LASTEXITCODE -ne 0) { throw "Failed: python $argsList" }
}
function Confirm($msg) {
  if ($Yes) { return }
  $r = Read-Host "$msg  [s/N]"
  if ($r -notin @("s", "S", "y", "Y")) { Write-Host "Cancelled."; exit 0 }
}

if ($Mock) {
  $env:MEM_MOCK = "1"
  Run @("screening/screen.py", "screen", "--mock")
  Run @("screening/kappa.py", "screen")
  Run @("screening/screen.py", "code", "--mock", "--include-bib-technical", "--ignore-pending")
  Run @("screening/kappa.py", "code")
  Run @("prisma/prisma.py")
  Write-Host "Mock OK (outputs in *_mock; not real results)." -ForegroundColor Green
  Remove-Item Env:\MEM_MOCK
  exit 0
}

if ($Tiebreak) {
  Run @("screening/screen.py", "tiebreak", "--dry-run")
  Confirm "Estimated tie-break cost is shown above. Run the third LLM on the conflicts?"
  Run @("screening/screen.py", "tiebreak")
  if (-not (Test-Path (Join-Path $ScreenOut "tiebreak_validation_sample.csv"))) {
    Run @("screening/human_sample.py", "--tiebreak")
  }
  Run @("screening/cost_report.py", "tiebreak")
  Run @("prisma/prisma.py")
  Write-Host ""
  Write-Host "TIE-BREAK DONE. Next:" -ForegroundColor Green
  Write-Host "  1) Blindly validate ..\results\screening\tiebreak_validation_sample.csv (human_decision include/exclude)"
  Write-Host "     Do not open tiebreak_validation_key.csv."
  Write-Host "  2) Review the 'uncertain' rows in conflicts_for_human.csv (llm_tiebreak in parentheses)."
  Write-Host "  3) make tiebreak-kappa  and then  make test-cost"
  exit 0
}

if ($TiebreakKappa) {
  Run @("screening/kappa.py", "tiebreak")
  Run @("prisma/prisma.py")
  exit 0
}

if ($TestCost) {
  # Same papers already coded by the reference models, now with the current
  # coding models (config.yaml coding_models or CODING_OPENAI_MODEL / CODING_ANTHROPIC_MODEL).
  Run @("screening/screen.py", "code", "--only-reference-cached", "--limit", "20", "--ignore-pending", "--dry-run")
  Confirm "Run the REAL coding of those papers with the current coding models?"
  Run @("screening/screen.py", "code", "--only-reference-cached", "--limit", "20", "--ignore-pending")
  Run @("screening/cost_report.py", "code")
  Run @("screening/code_compare.py")
  Write-Host "Cached responses (per model): a full run (make phase2) will not pay for them again." -ForegroundColor Green
  Write-Host "See results/screening/code_model_comparison.csv (fields with low_agreement_flag=1)." -ForegroundColor Green
  exit 0
}

if ($CodeCompare) {
  Run @("screening/code_compare.py")
  exit 0
}

if ($Phase -eq "1") {
  if ($RerunSearch -or -not (Test-Path (Join-Path $SearchOut "records_dedup.csv"))) {
    Run @("search/search.py")
    Run @("search/snowball.py")
  } else {
    Write-Host "Using the frozen search (results/search/records_dedup.csv)." -ForegroundColor Yellow
  }
  Run @("screening/screen.py", "screen", "--dry-run")
  Confirm "Review the estimated cost above. Run the screening with the two LLMs?"
  Run @("screening/screen.py", "screen")
  Run @("screening/kappa.py", "screen")
  if (-not (Test-Path (Join-Path $ScreenOut "human_validation_sample.csv"))) {
    Run @("screening/human_sample.py")
  }
  Run @("prisma/prisma.py")
  Write-Host ""
  Write-Host "PHASE 1 DONE. Now fill human_decision in:" -ForegroundColor Green
  Write-Host "  ..\results\screening\conflicts_for_human.csv     (conflicts between LLMs)"
  Write-Host "  ..\results\screening\human_validation_sample.csv (blind sample of 50)"
  Write-Host "and then run: .\run_all.ps1 -Phase 2"
}

if ($Phase -eq "2") {
  Run @("screening/kappa.py", "human")
  if (Test-Path (Join-Path $ScreenOut "tiebreak_results.csv")) {
    & $py "screening/kappa.py" "tiebreak"   # does not stop if human decisions are still missing
  }
  Run @("screening/screen.py", "code", "--include-bib-technical", "--dry-run")
  Confirm "Review the estimated coding cost. Run the coding?"
  Run @("screening/screen.py", "code", "--include-bib-technical")
  Run @("screening/kappa.py", "code")
  Run @("bibliometrics/network.py", "--corpus", "included")
  Run @("bibliometrics/topics.py", "--corpus", "included")
  Run @("prisma/prisma.py")
  Write-Host "PHASE 2 DONE." -ForegroundColor Green
}
