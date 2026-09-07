[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

$projectRoot = $PSScriptRoot
$paperDir = Join-Path $projectRoot 'paper'
$sourceFile = Join-Path $paperDir 'paper-zh.tex'
$buildDir = Join-Path $paperDir 'tmp\build-paper-zh'
$outputPdf = Join-Path $paperDir 'paper-zh.pdf'

if (-not (Test-Path -LiteralPath $sourceFile)) {
    throw "LaTeX source not found: $sourceFile"
}

$xelatex = Get-Command xelatex -ErrorAction Stop
$xdvipdfmx = Get-Command xdvipdfmx -ErrorAction Stop
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

function Wait-FileWritable {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [int]$TimeoutSeconds = 20
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }

    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        try {
            $stream = [System.IO.File]::Open(
                $Path,
                [System.IO.FileMode]::Open,
                [System.IO.FileAccess]::ReadWrite,
                [System.IO.FileShare]::None
            )
            $stream.Dispose()
            return
        }
        catch {
            Start-Sleep -Milliseconds 250
        }
    }

    throw "Timed out waiting for file to become writable: $Path"
}

function Invoke-XeLaTeXPass {
    param([int]$Pass)

    Write-Host "XeLaTeX pass $Pass/2..."
    & $xelatex.Source `
        '-no-pdf' `
        '-synctex=1' `
        '-interaction=nonstopmode' `
        '-halt-on-error' `
        "-output-directory=$buildDir" `
        $sourceFile
    if ($LASTEXITCODE -ne 0) {
        throw "XeLaTeX pass $Pass failed with exit code $LASTEXITCODE. See $buildDir\paper-zh.log"
    }

    Wait-FileWritable -Path (Join-Path $buildDir 'paper-zh.log')
}

function Copy-FileWithRetry {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination,
        [int]$TimeoutSeconds = 8
    )

    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    do {
        try {
            Copy-Item -LiteralPath $Source -Destination $Destination -Force
            return $true
        }
        catch [System.IO.IOException] {
            Start-Sleep -Milliseconds 500
        }
    } while ([DateTime]::UtcNow -lt $deadline)

    return $false
}

Push-Location $paperDir
try {
    Invoke-XeLaTeXPass -Pass 1
    Invoke-XeLaTeXPass -Pass 2

    $xdvFile = Join-Path $buildDir 'paper-zh.xdv'
    $builtPdf = Join-Path $buildDir 'paper-zh.pdf'
    if (-not (Test-Path -LiteralPath $xdvFile)) {
        throw "XDV output not found: $xdvFile"
    }

    Write-Host 'Converting XDV to PDF...'
    Wait-FileWritable -Path $builtPdf
    & $xdvipdfmx.Source '-E' '-V' '7' '-o' $builtPdf $xdvFile
    if ($LASTEXITCODE -ne 0) {
        throw "xdvipdfmx failed with exit code $LASTEXITCODE"
    }

    $publishedPdf = $outputPdf
    if (-not (Copy-FileWithRetry -Source $builtPdf -Destination $outputPdf)) {
        $publishedPdf = Join-Path $paperDir 'paper-zh-compiled.pdf'
        if (-not (Copy-FileWithRetry -Source $builtPdf -Destination $publishedPdf)) {
            $publishedPdf = $builtPdf
        }
        Write-Warning "paper-zh.pdf is open in a PDF viewer. The compiled PDF was saved as: $publishedPdf"
    }

    $builtSyncTeX = Join-Path $buildDir 'paper-zh.synctex.gz'
    $outputSyncTeX = Join-Path $paperDir 'paper-zh.synctex.gz'
    if (($publishedPdf -eq $outputPdf) -and (Test-Path -LiteralPath $builtSyncTeX)) {
        if (-not (Copy-FileWithRetry -Source $builtSyncTeX -Destination $outputSyncTeX)) {
            Write-Warning 'The PDF was updated, but paper-zh.synctex.gz is still in use and was not replaced.'
        }
    }

    Write-Host "Compiled successfully: $publishedPdf"
}
finally {
    Pop-Location
}
