[CmdletBinding()]
param(
    [switch]$Offline,
    [string]$KaggleCommand = 'kaggle'
)

# Read-only collection. No kernel push, dataset writes, training, or inference.
$ErrorActionPreference = 'Stop'
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
$suffix = [Guid]::NewGuid().ToString('N').Substring(0, 8)
$outputRoot = Join-Path $repoRoot "outputs\strategy_b_prelaunch\${stamp}_${suffix}"
New-Item -ItemType Directory -Path $outputRoot -ErrorAction Stop | Out-Null
$utf8 = New-Object System.Text.UTF8Encoding($false)
$records = New-Object 'System.Collections.Generic.List[object]'

function Write-JsonFile {
    param([string]$Path, [object]$Value)
    [IO.File]::WriteAllText($Path, (ConvertTo-Json -InputObject $Value -Depth 12), $utf8)
}

function Invoke-ReadOnlyKaggle {
    param([string]$Name, [string[]]$CliArgs)
    $allowed = @('kernels pull', 'kernels status', 'datasets files', 'datasets metadata', 'datasets download')
    $verb = ($CliArgs | Select-Object -First 2) -join ' '
    if (($CliArgs -join ' ') -ne '--version' -and $verb -notin $allowed) {
        throw "Command is outside the read-only allowlist: $verb"
    }
    Write-Host ("Collecting {0}" -f $Name)
    $exitCode = -1
    $lines = @()
    try {
        # Windows PowerShell can wrap native stderr as ErrorRecord objects.
        $priorPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $lines = @(& $KaggleCommand @CliArgs 2>&1 | ForEach-Object { $_.ToString() })
            $exitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $priorPreference
        }
    } catch {
        $lines = @($_.Exception.Message)
    }
    [IO.File]::WriteAllLines((Join-Path $outputRoot "$Name.txt"), [string[]]$lines, $utf8)
    $records.Add([pscustomobject]@{
        name = $Name; arguments = $CliArgs; exit_code = $exitCode
        captured_utc = [DateTime]::UtcNow.ToString('o')
    })
    if ($exitCode -ne 0) { Write-Warning "$Name failed; retained the output and stopped collection."; throw "$Name failed (exit $exitCode)" }
}

$protectedPaths = @(
    (Join-Path $repoRoot '..\AMI2026\main.tex'),
    (Join-Path $repoRoot '..\AMI2026\references.bib')
)
$protectedBefore = @($protectedPaths | ForEach-Object {
    $fileHash = Get-FileHash -LiteralPath $_ -Algorithm SHA256
    [pscustomobject]@{ path = [IO.Path]::GetFullPath($_); sha256 = $fileHash.Hash.ToLowerInvariant() }
})
$relativeInputs = @(
    'data\vigoemotions\train.csv', 'data\vigoemotions\val.csv', 'data\vigoemotions\test.csv',
    'data\emoji2vec.bin', 'docs\label_dict.json', 'docs\patterns.json', 'docs\teencode4.txt', 'docs\emojis.json',
    'scripts\run_decisive_ablations.py', 'src\c3_clean\model.py', 'src\c3_clean\losses.py',
    'scripts\collect_strategy_b_prelaunch.ps1'
)
$inputHashes = @($relativeInputs | ForEach-Object {
    $fullPath = Join-Path $repoRoot $_
    $fileHash = Get-FileHash -LiteralPath $fullPath -Algorithm SHA256
    [pscustomobject]@{ relative_path = $_; bytes = (Get-Item -LiteralPath $fullPath).Length; sha256 = $fileHash.Hash.ToLowerInvariant() }
})
Write-JsonFile (Join-Path $outputRoot 'local_hashes.json') $inputHashes
$splitInventory = @('train', 'val', 'test') | ForEach-Object {
    $splitName = $_
    $rows = @(Import-Csv -LiteralPath (Join-Path $repoRoot "data\vigoemotions\$splitName.csv") -Encoding UTF8)
    [pscustomobject]@{
        split = $splitName; rows = $rows.Count
        unique_ids = @($rows.id | Sort-Object -Unique).Count
        note = 'Inventory only; local bytes have not been established as the authoritative Kaggle input version.'
    }
}
Write-JsonFile (Join-Path $outputRoot 'local_split_inventory.json') @($splitInventory)
$status = 'OFFLINE_ONLY'
try {
    if (-not $Offline) {
        $null = Get-Command $KaggleCommand -ErrorAction Stop
        Invoke-ReadOnlyKaggle 'cli_version' @('--version')
        $kernelRef = 'nhatphatnguyen/emovis-decisive-ablation-experiments'
        $kernelDir = Join-Path $outputRoot 'historical_kernel'
        New-Item -ItemType Directory -Path $kernelDir | Out-Null
        Invoke-ReadOnlyKaggle 'historical_kernel_status' @('kernels', 'status', $kernelRef)
        Invoke-ReadOnlyKaggle 'historical_kernel_pull' @('kernels', 'pull', $kernelRef, '-p', $kernelDir, '-m')
        foreach ($slug in @('vigoemotions', 'emovis-decisive')) {
            $datasetDir = Join-Path $outputRoot $slug
            New-Item -ItemType Directory -Path $datasetDir | Out-Null
            $datasetRef = "nhatphatnguyen/$slug"
            Invoke-ReadOnlyKaggle "${slug}_files_first_page" @('datasets', 'files', $datasetRef, '--csv', '--page-size', '100')
            Invoke-ReadOnlyKaggle "${slug}_metadata" @('datasets', 'metadata', $datasetRef, '-p', $datasetDir)
        }
        # User-listed size is about 16 MB. Leave this ZIP unextracted and hash it.
        Invoke-ReadOnlyKaggle 'vigoemotions_download' @('datasets', 'download', 'nhatphatnguyen/vigoemotions', '-p', (Join-Path $outputRoot 'vigoemotions'))
        $status = 'COLLECTED_NOT_LAUNCH_READY'
    }
} catch {
    $status = 'COLLECTION_FAILED'
    [IO.File]::WriteAllText((Join-Path $outputRoot 'failure.txt'), $_.Exception.Message, $utf8)
} finally {
    Write-JsonFile (Join-Path $outputRoot 'commands.json') ($records.ToArray())
    $protectedAfter = @($protectedPaths | ForEach-Object {
        $fileHash = Get-FileHash -LiteralPath $_ -Algorithm SHA256
        [pscustomobject]@{ path = [IO.Path]::GetFullPath($_); sha256 = $fileHash.Hash.ToLowerInvariant() }
    })
    $protectedUnchanged = (ConvertTo-Json -InputObject $protectedBefore -Compress) -eq (ConvertTo-Json -InputObject $protectedAfter -Compress)
    Write-JsonFile (Join-Path $outputRoot 'collection_status.json') ([ordered]@{
        status = $status; finished_utc = [DateTime]::UtcNow.ToString('o')
        offline_only = [bool]$Offline; training_started = $false; inference_started = $false
        kernel_submitted = $false; accelerator_enabled = $false
        manuscript_unchanged = $protectedUnchanged
        protected_before = $protectedBefore; protected_after = $protectedAfter
        gpu_quota = '[VERIFY: owner must provide current quota and active session state]'
        dataset_file_listing = 'First page only; check for a continuation token before treating as complete.'
    })
    $outputHashes = @(Get-ChildItem -LiteralPath $outputRoot -Recurse -File | ForEach-Object {
        $fileHash = Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256
        [pscustomobject]@{
            relative_path = $_.FullName.Substring($outputRoot.Length + 1)
            bytes = $_.Length; sha256 = $fileHash.Hash.ToLowerInvariant()
        }
    })
    Write-JsonFile (Join-Path $outputRoot 'output_checksums.json') $outputHashes
    Write-Host "Collection folder: $outputRoot"
    Write-Host "Status: $status"
    Write-Host "Manuscript unchanged: $protectedUnchanged"
}
if ($status -eq 'COLLECTION_FAILED' -or -not $protectedUnchanged) { exit 1 }
