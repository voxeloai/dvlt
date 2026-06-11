#Requires -Version 5.1
<#
.SYNOPSIS
  Create or attach a RunPod network volume + GPU pod for dvlt (Déjà View).

.DESCRIPTION
  5th instance of the runpod-persistent-gpu-pod pattern (bypass-conda variant).
  Idempotent on volume (reuses by name+DC); refuses to create a duplicate pod.

  Defaults: RTX A6000 48GB (DVLT inference is ~5GB, but 48GB holds the bake-off
  baselines too), 60GB volume, auto-discovered volume-capable DC ranked by stock.

.NOTES
  Required in YOUR shell (never in this file):
    RUNPOD_API_KEY  authenticates runpodctl, OR run: runpodctl doctor (cached)
  HF_TOKEN is NOT needed — nvidia/dvlt is public (non-gated).

.EXAMPLE
  .\scripts\deploy.ps1
  .\scripts\deploy.ps1 -DataCenter US-KS-2
#>

[CmdletBinding()]
param(
    [string] $PodName        = $(if ($env:POD_NAME)        { $env:POD_NAME }        else { 'dvlt' }),
    [string] $VolumeName     = $(if ($env:VOLUME_NAME)     { $env:VOLUME_NAME }     else { 'dvlt-workspace' }),
    [int]    $VolumeSizeGB   = $(if ($env:VOLUME_SIZE_GB)  { [int]$env:VOLUME_SIZE_GB }  else { 60 }),
    [string] $GpuId          = $(if ($env:GPU_ID)          { $env:GPU_ID }          else { 'NVIDIA RTX A6000' }),
    [int]    $GpuCount       = $(if ($env:GPU_COUNT)       { [int]$env:GPU_COUNT }  else { 1 }),
    # Tag schema: 1.0.X-cuXXXX-torchYYY-ubuntuYYYY. Confirm on Docker Hub before deploy.
    [string] $PodImage       = $(if ($env:POD_IMAGE)       { $env:POD_IMAGE }       else { 'runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404' }),
    [int]    $ContainerDiskGB= $(if ($env:CONTAINER_DISK_GB){ [int]$env:CONTAINER_DISK_GB } else { 50 }),
    [string] $DataCenter     = $(if ($env:DATA_CENTER_ID)  { $env:DATA_CENTER_ID }  else { 'auto' }),
    [ValidateSet('SECURE','COMMUNITY')]
    [string] $CloudType      = $(if ($env:CLOUD_TYPE)      { $env:CLOUD_TYPE }      else { 'SECURE' })
)

$ErrorActionPreference = 'Continue'
try { $PSNativeCommandUseErrorActionPreference = $false } catch {}
try { $PSNativeCommandArgumentPassing = 'Legacy' } catch {}

function Log  { param($Msg) Write-Host "[deploy] $Msg" -ForegroundColor Cyan }
function Warn { param($Msg) Write-Host "[deploy] $Msg" -ForegroundColor Yellow }
function Die  { param($Msg) Write-Host "[deploy] $Msg" -ForegroundColor Red; exit 1 }

function ConvertFrom-RunpodJson {
    param([string] $Json)
    if (-not $Json) { return @() }
    if ($PSVersionTable.PSVersion.Major -ge 6) {
        try {
            $parsed = $Json | ConvertFrom-Json -Depth 100 -AsHashtable
            if ($parsed -is [System.Collections.IList]) { return @($parsed) }
            elseif ($parsed) { return @($parsed) }
            return @()
        } catch { Warn "ConvertFrom-Json failed: $($_.Exception.Message)"; return @() }
    } else {
        try {
            Add-Type -AssemblyName System.Web.Extensions -ErrorAction Stop
            $jss = New-Object System.Web.Script.Serialization.JavaScriptSerializer
            $jss.MaxJsonLength = 256MB
            $parsed = $jss.DeserializeObject($Json)
            if ($parsed -is [System.Collections.IList]) { return @($parsed) }
            elseif ($parsed) { return @($parsed) }
            return @()
        } catch { Warn "JavaScriptSerializer failed: $($_.Exception.Message)"; return @() }
    }
}

# ── Pre-flight ──
if (-not (Get-Command runpodctl -ErrorAction SilentlyContinue)) {
    Die "runpodctl not on PATH. Verify with: where.exe runpodctl"
}
Log "Using runpodctl: $((Get-Command runpodctl).Source)"

if (-not $env:RUNPOD_API_KEY) {
    $userOut = (runpodctl user 2>&1) | Out-String
    if ($userOut -match '"error"') {
        ($userOut -split "`n") | ForEach-Object { Write-Host "  | $_" }
        Die "Auth failed. Run: runpodctl doctor (paste your API key when prompted)."
    }
    try {
        $user = $userOut | ConvertFrom-Json
        if (-not ($user.id -or $user.email -or $user.userId)) {
            ($userOut -split "`n") | ForEach-Object { Write-Host "  | $_" }
            Die "Auth check failed."
        }
        $balance = [math]::Round([double]$user.clientBalance, 2)
        Log ("Account: {0} (balance `${1}, spend limit `${2})" -f $user.email, $balance, $user.spendLimit)
    } catch {
        ($userOut -split "`n") | ForEach-Object { Write-Host "  | $_" }
        Die "Auth check failed."
    }
}

# ── Network volume — reuse or create ──
Log "Looking for existing volume named '$VolumeName'"
$volumeRaw = (runpodctl network-volume list -o json 2>$null) | Out-String
$volumeList = @()
try { $volumeList = @($volumeRaw | ConvertFrom-Json) } catch { $volumeList = @() }

function Get-VolumeDc {
    param($Volume)
    $dc = $Volume.dataCenterId
    if (-not $dc) { $dc = $Volume.dataCenter }
    if (-not $dc) { $dc = $Volume.location }
    [string]$dc
}

$matchingVolumes = @($volumeList | Where-Object { $_.name -eq $VolumeName })
$existingByDc = @{}
foreach ($v in $matchingVolumes) {
    $dc = Get-VolumeDc -Volume $v
    if ($dc) { $existingByDc[$dc] = $v }
}

if ($matchingVolumes.Count -gt 0) {
    Log "Found $($matchingVolumes.Count) existing volume(s) named '$VolumeName':"
    foreach ($v in $matchingVolumes) {
        Log ("  - id={0,-12}  dc={1}" -f $v.id, (Get-VolumeDc -Volume $v))
    }
}

$VolumeId = $null
if ($DataCenter -ne 'auto') {
    if ($existingByDc.ContainsKey($DataCenter)) {
        $VolumeId = [string]$existingByDc[$DataCenter].id
        Log "Reusing existing volume in $DataCenter`: $VolumeId"
    } else {
        Log "No existing '$VolumeName' in $DataCenter; will create one."
    }
}

$VolumeSupportedDCs = @(
    'CA-MTL-3','CA-MTL-4','EU-CZ-1','EU-NL-1','EU-RO-1',
    'EUR-IS-3','EUR-NO-1',
    'US-CA-2','US-IL-1','US-KS-2','US-MO-1','US-MO-2',
    'US-NC-2','US-NE-1','US-TX-3','US-WA-1'
)

if ($DataCenter -eq 'auto') {
    Log "Scanning datacenters for stock of '$GpuId'"
    $rawJson = (& runpodctl datacenter list -o json 2>$null) | Out-String
    $dcList = ConvertFrom-RunpodJson -Json $rawJson
    Log "  parsed $($dcList.Count) datacenters"

    $rank = @{ 'High' = 1; 'Medium' = 2; 'Low' = 3 }
    $candidates = New-Object System.Collections.ArrayList
    foreach ($dc in $dcList) {
        $dcId       = [string]$dc['id']
        $dcLocation = [string]$dc['location']
        $gpuAvail   = $dc['gpuAvailability']
        if (-not $gpuAvail) { continue }

        $entry = $null
        foreach ($g in $gpuAvail) {
            if ([string]$g['gpuId'] -eq $GpuId) { $entry = $g; break }
        }
        if (-not $entry) { continue }

        $status = [string]$entry['stockStatus']
        if ([string]::IsNullOrWhiteSpace($status)) { continue }
        if ($status -eq 'Unavailable') { continue }

        $sortKey = 99
        if ($rank.ContainsKey($status)) { $sortKey = $rank[$status] }
        $supportsVolume = $VolumeSupportedDCs -contains $dcId

        $obj = [PSCustomObject]@{
            Id              = $dcId
            Location        = $dcLocation
            Stock           = $status
            SortKey         = [int]$sortKey
            SupportsVolume  = [bool]$supportsVolume
        }
        [void]$candidates.Add($obj)
    }

    $volumeCapable = @($candidates | Where-Object { $_.SupportsVolume })
    if ($volumeCapable.Count -eq 0) {
        Warn "No volume-capable datacenter is currently reporting stock for '$GpuId'."
        Warn "Run with -DataCenter <id> to override. Aborting (don't orphan a volume in a stockless DC)."
        Die "No stock found."
    } else {
        $sorted = @($volumeCapable | Sort-Object SortKey, Id)
        Log "Volume-capable candidate DCs (sorted High > Medium > Low):"
        foreach ($c in $sorted) {
            Log ("  - {0,-10}  loc={1,-15}  stock={2}" -f $c.Id, $c.Location, $c.Stock)
        }
        $DataCenter = [string]$sorted[0].Id
        Log "Picked: $DataCenter ($($sorted[0].Stock) stock)"
    }

    if ($existingByDc.ContainsKey($DataCenter)) {
        $VolumeId = [string]$existingByDc[$DataCenter].id
        Log "Found existing '$VolumeName' in $DataCenter`: $VolumeId  (will reuse)"
    }
}

$DataCenter = ([string]$DataCenter).Trim()
if ($DataCenter -match '\s' -or $DataCenter -match ',') {
    Die "Internal bug: DataCenter contains whitespace or a comma: '$DataCenter'. Aborting."
}
if (-not ($DataCenter -match '^[A-Za-z0-9\-]+$')) {
    Die "Internal bug: DataCenter looks malformed: '$DataCenter'. Aborting."
}
Log "Using DATA_CENTER_ID=$DataCenter"

if (-not $VolumeId) {
    Log "Creating volume: name=$VolumeName size=${VolumeSizeGB}GB dc=$DataCenter"
    $createOut = (runpodctl network-volume create `
        --name $VolumeName `
        --size $VolumeSizeGB `
        --data-center-id $DataCenter `
        -o json 2>&1) | Out-String
    try {
        $created = $createOut | ConvertFrom-Json
        $VolumeId = $created.id
    } catch {
        Die "Volume create returned non-JSON: $createOut"
    }
    if (-not $VolumeId) { Die "Volume create failed: $createOut" }
    Log "Created volume: $VolumeId"
}

# ── Pod — refuse duplicates ──
$podList = @()
try {
    $podList = @((runpodctl pod list -o json 2>$null) | ConvertFrom-Json)
} catch { $podList = @() }

$existingPod = $podList | Where-Object { $_.name -eq $PodName } | Select-Object -First 1
if ($existingPod) {
    Warn "Pod '$PodName' already exists (id=$($existingPod.id), status=$($existingPod.desiredStatus))."
    Warn "Refusing to create a duplicate. Stop or rename, or pass -PodName <other>."
    return
}

$envHash = @{
    PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
}
if ($env:HF_TOKEN) { $envHash['HF_TOKEN'] = $env:HF_TOKEN }
$envJson = $envHash | ConvertTo-Json -Compress
$envJsonArg = $envJson -replace '"', '\"'

# ── Create the pod (with retry — stock fluctuates) ──
Log "Creating pod: name=$PodName gpu=$GpuId x$GpuCount dc=$DataCenter"
Log "  image=$PodImage"
Log "  volume=$VolumeId mount=/workspace size=${VolumeSizeGB}GB"

$PodId = $null
$podOut = $null
for ($attempt = 1; $attempt -le 6; $attempt++) {
    if ($attempt -gt 1) {
        Log "Retry attempt $attempt/6 after 30s backoff"
        Start-Sleep -Seconds 30
    }
    $podOut = (runpodctl pod create `
        --name $PodName `
        --cloud-type $CloudType `
        --gpu-id $GpuId `
        --gpu-count $GpuCount `
        --container-disk-in-gb $ContainerDiskGB `
        --data-center-ids $DataCenter `
        --network-volume-id $VolumeId `
        --volume-mount-path '/workspace' `
        --image $PodImage `
        --env $envJsonArg `
        --ssh `
        --ports '22/tcp' `
        -o json 2>&1) | Out-String

    try {
        $pod = $podOut | ConvertFrom-Json
        if ($pod.id) { $PodId = $pod.id; break }
    } catch {}

    if ($podOut -match 'no longer any instances available' -or
        $podOut -match 'no instances available' -or
        $podOut -match 'capacity') {
        Warn "Stock unavailable in $DataCenter on attempt $attempt. Will retry."
        continue
    }
    Die "Pod create failed (attempt $attempt): $podOut"
}

if (-not $PodId) {
    Warn "Pod create failed after 6 attempts. The DC '$DataCenter' has no '$GpuId' stock right now."
    Warn "Options: (1) wait + re-run, (2) delete the volume + re-run for fresh auto-pick, (3) -DataCenter <id>."
    Die "All retries exhausted: $podOut"
}

Log "Pod created: $PodId"
Log "Waiting for pod to enter RUNNING with SSH ready..."

$podInfo = $null
$sshReady = $false
for ($i = 1; $i -le 30; $i++) {
    try {
        $podInfo = (runpodctl pod get $PodId -o json 2>$null) | ConvertFrom-Json
        if ($podInfo.ssh -and -not $podInfo.ssh.error) { $sshReady = $true; break }
    } catch { }
    Start-Sleep -Seconds 10
}

Write-Host ""
Write-Host "[deploy] DONE" -ForegroundColor Green
Write-Host "  pod id:     $PodId"
Write-Host "  status:     $(if ($podInfo) { $podInfo.desiredStatus } else { '?' })"
Write-Host "  volume id:  $VolumeId"
Write-Host ""

if ($sshReady -and $podInfo.ssh.ip -and $podInfo.ssh.port) {
    Write-Host "SSH:"
    if ($podInfo.ssh.ssh_command) {
        Write-Host "  $($podInfo.ssh.ssh_command)"
    } else {
        Write-Host "  ssh -i $($podInfo.ssh.ssh_key.path) -p $($podInfo.ssh.port) root@$($podInfo.ssh.ip)"
    }
} else {
    Write-Host "SSH:"
    Write-Host "  pod RUNNING but SSH not yet ready after $i polls (image probably still pulling)."
    Write-Host "  Re-query: runpodctl pod get $PodId -o json | ConvertFrom-Json | Select-Object -Expand ssh"
}
Write-Host ""
Write-Host "REMINDER: SSH port may change on stop/start. Always re-query before re-connecting."
Write-Host ""
Write-Host "Next steps (on the pod):"
Write-Host "  cd /workspace"
Write-Host "  git clone https://github.com/voxeloai/dvlt.git"
Write-Host "  cd dvlt && git checkout voxelo/main"
Write-Host "  REPO_REMOTE=https://github.com/voxeloai/dvlt.git bash scripts/bootstrap.sh   # cycle 1: env"
Write-Host "  source /workspace/activate.sh"
Write-Host "  # cycle 2: weights + smoke"
Write-Host "  DVLT_DOWNLOAD_WEIGHTS=1 bash scripts/bootstrap.sh"
Write-Host "  python scripts/smoke.py --input <scene_dir_or_video>"
