# Convert the report .docx files to PDF with Microsoft Word (COM), then render page images with PyMuPDF.
param([string]$ToolPy)
$ErrorActionPreference = 'Stop'
$docs = @('E:\CV\work\report\CSE437_P5_IEEE_Report.docx', 'E:\CV\work\report\public\CSE437_P5_IEEE_Report_public.docx')
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    foreach ($d in $docs) {
        $doc = $word.Documents.Open($d, $false, $true)
        $pdf = [IO.Path]::ChangeExtension($d, '.pdf')
        $doc.SaveAs2($pdf, 17)
        $pages = $doc.ComputeStatistics(2)
        $doc.Close($false)
        "$pdf : $pages pages"
    }
} finally { $word.Quit() }
& $ToolPy -c "
import fitz, os
for pdf in (r'E:\CV\work\report\CSE437_P5_IEEE_Report.pdf',):
    d = fitz.open(pdf); out = r'C:\Users\ASUS\AppData\Local\Temp\claude\29e20231dc6ece45\bc7d3553-eeab-4c6f-9263-095d9f75797a\scratchpad\pages'
    os.makedirs(out, exist_ok=True)
    for i, p in enumerate(d): p.get_pixmap(dpi=80).save(os.path.join(out, f'p{i+1}.png'))
    print(pdf, len(d), 'pages rendered')
"
