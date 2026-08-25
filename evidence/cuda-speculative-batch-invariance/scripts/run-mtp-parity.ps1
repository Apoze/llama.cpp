param(
    [Parameter(Mandatory)] [string]$LlamaServer,
    [Parameter(Mandatory)] [string]$Model,
    [string]$OutputDirectory = (Join-Path $PWD "mtp-batch-invariance-results"),
    [int]$Port = 18089,
    [int]$Rounds = 3,
    [int]$NPredict = 128
)

$ErrorActionPreference = "Stop"

function Wait-Ready([Diagnostics.Process]$Process) {
    $deadline = (Get-Date).AddMinutes(5)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) { throw "llama-server exited with code $($Process.ExitCode)" }
        try {
            if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2).status -eq "ok") { return }
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    throw "llama-server startup timeout"
}

function Get-Sha256([object]$Value) {
    $bytes = [Text.Encoding]::UTF8.GetBytes([string]$Value)
    return -join ([Security.Cryptography.SHA256]::Create().ComputeHash($bytes) | ForEach-Object { $_.ToString("x2") })
}

function Wait-PortFree {
    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-Date) -lt $deadline) {
        if (-not (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) { return }
        Start-Sleep -Milliseconds 250
    }
    throw "Port $Port did not close after llama-server stopped"
}

$prompts = @(
    "Return only the next prime after 1000.",
    "Explain in two sentences why seasons occur.",
    "Write a four-line dialogue between a pilot and a mechanic.",
    "List five edge cases for parsing a CSV row.",
    "Summarize the tradeoff between latency and throughput in one paragraph.",
    "Continue: The sealed door opened only when the lights went out.",
    "Give a concise proof that the sum of two even integers is even.",
    "Design three tests for a cancellable HTTP request.",
    "Translate to French: The system recovered without losing state.",
    "Write JSON with keys status, retries, and elapsed_ms.",
    "Compare breadth-first search and depth-first search briefly.",
    "Propose a safe rollback plan for a database migration.",
    "Describe a quiet coastal town at dawn in 80 words.",
    "Solve step by step: 17 * 23 - 41.",
    "Name four causes of nondeterministic GPU output.",
    "Write a Python function signature for binary search, no implementation.",
    "Explain what an idempotent API operation is with one example.",
    "Create a checklist for reviewing a small bug fix.",
    "Continue for one paragraph: Mara placed the black box on the bench.",
    "Give three reasons to prefer a minimal patch.",
    "What is the difference between authentication and authorization?",
    "Write a haiku about a graphics card under load.",
    "Identify the next term: 2, 6, 12, 20, 30.",
    "Explain how speculative decoding can preserve output quality.",
    "Return a Markdown table with columns name and value and two rows."
)

function Invoke-Arm([string]$Name, [bool]$UseMtp, [int]$Round) {
    $prefix = Join-Path $OutputDirectory "$Name-round-$Round"
    $quotedModel = '"' + ($Model -replace '"', '\"') + '"'
    $arguments = @(
        "-m", $quotedModel, "--host", "127.0.0.1", "--port", "$Port", "-ngl", "999",
        "-c", "8192", "-np", "1", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--batch-size", "2048", "--ubatch-size", "1024", "--jinja", "--reasoning", "off",
        "--no-prefill-assistant", "--no-context-shift"
    )
    if ($UseMtp) {
        $arguments += @("--spec-type", "draft-mtp", "--spec-draft-n-min", "1", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0")
    }

    $process = Start-Process -FilePath $LlamaServer -ArgumentList $arguments -PassThru -RedirectStandardOutput "$prefix.stdout.log" -RedirectStandardError "$prefix.stderr.log"
    try {
        Wait-Ready $process
        $results = @()
        for ($i = 0; $i -lt $prompts.Count; $i++) {
            $body = @{
                prompt = $prompts[$i]; temperature = 0.0; top_k = 1; top_p = 1.0; min_p = 0.0
                repeat_penalty = 1.0; seed = 38199; n_predict = $NPredict; stream = $false
                cache_prompt = $false; return_tokens = $true
            } | ConvertTo-Json -Compress
            $response = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/completion" -ContentType "application/json" -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 600
            $results += [pscustomobject]@{
                round = $Round
                arm = $Name
                prompt_index = $i
                token_sha256 = Get-Sha256 ($response.tokens -join ",")
                content_sha256 = Get-Sha256 $response.content
                tokens = $response.tokens.Count
                predicted_per_second = $response.timings.predicted_per_second
            }
        }
        return $results
    } finally {
        if (-not $process.HasExited) { Stop-Process -Id $process.Id -Force }
        $process.WaitForExit()
        Wait-PortFree
    }
}

if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is already in use. Stop the existing server or select another port."
}

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$all = @()
for ($round = 1; $round -le $Rounds; $round++) {
    $all += Invoke-Arm "vanilla" $false $round
    $all += Invoke-Arm "mtp-2" $true $round
}
$all | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $OutputDirectory "results.json") -Encoding UTF8

$mismatches = @()
foreach ($round in 1..$Rounds) {
    foreach ($i in 0..($prompts.Count - 1)) {
        $vanilla = $all | Where-Object { $_.round -eq $round -and $_.arm -eq "vanilla" -and $_.prompt_index -eq $i }
        $mtp = $all | Where-Object { $_.round -eq $round -and $_.arm -eq "mtp-2" -and $_.prompt_index -eq $i }
        if ($vanilla.token_sha256 -ne $mtp.token_sha256 -or $vanilla.content_sha256 -ne $mtp.content_sha256) {
            $mismatches += [pscustomobject]@{ round = $round; prompt_index = $i }
        }
    }
}

$summary = [pscustomobject]@{
    comparisons = $Rounds * $prompts.Count
    mismatches = $mismatches.Count
    mismatch_details = $mismatches
}
$summary | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $OutputDirectory "summary.json") -Encoding UTF8
$summary
if ($mismatches.Count -ne 0) { exit 1 }
