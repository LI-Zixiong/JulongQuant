# Serial full pull: misc -> by_date -> by_stock (resumable; re-run to continue).
# misc first: produces stock_basic, which by_stock depends on.
$ErrorActionPreference = 'Continue'
$log = 'D:\JulongQuant\temp\tushare_pull_all.log'
$python = 'D:\JulongQuant\.venv\Scripts\python.exe'

function Run-Step([string]$label, [string]$argsLine) {
    "=== $label started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" |
        Out-File -Append -Encoding utf8 $log
    $p = Start-Process -FilePath $python -ArgumentList $argsLine `
        -WorkingDirectory 'D:\JulongQuant' `
        -RedirectStandardOutput "D:\JulongQuant\temp\pull_$label.log" `
        -RedirectStandardError "D:\JulongQuant\temp\pull_$label.err.log" `
        -WindowStyle Hidden -PassThru
    $p.WaitForExit()
    "=== $label finished exit=$($p.ExitCode) $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" |
        Out-File -Append -Encoding utf8 $log
}

Run-Step 'misc' '-m scripts.dataset.tushare_pull.misc'
Run-Step 'by_date' '-m scripts.dataset.tushare_pull.by_date --start 20120101'
Run-Step 'by_stock' '-m scripts.dataset.tushare_pull.by_stock --start 20120101'
'ALL_DONE' | Out-File -Append -Encoding utf8 $log
