$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$path=(Resolve-Path '../../报告/ABCDF选样与新旧知识平衡实验报告.docx').Path
$pdf=[System.IO.Path]::ChangeExtension($path,'pdf')
$word=New-Object -ComObject Word.Application
$word.Visible=$false
$word.DisplayAlerts=0
try {
 $doc=$word.Documents.Open($path,$false,$true,$false)
 $doc.Repaginate()
 $doc.ExportAsFixedFormat($pdf,17)
 Write-Output ($doc.ComputeStatistics(2))
 $doc.Close(0)
} finally { $word.Quit(0) }
