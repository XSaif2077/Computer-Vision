# Convert the report .docx files to PDF with Microsoft Word (COM), then render page images with PyMuPDF (optional check).
# The submitted PDF is compiled from the .tex with pdflatex + IEEEtran (see README); this script checks the Word copies.
param([string]$ToolPy, [string]$CV = 'D:\CV')
$ErrorActionPreference = 'Stop'
$docs = @("$CV\work\report\CSE437_P5_IEEE_Report.docx", "$CV\work\report\public\CSE437_P5_IEEE_Report_public.docx")
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    foreach ($d in $docs) {
        $doc = $word.Documents.Open($d, $false, $true)
        $pdf = [IO.Path]::ChangeExtension($d, '.word.pdf')     # keeps the LaTeX PDF untouched
        $doc.SaveAs2($pdf, 17)
        $pages = $doc.ComputeStatistics(2)
        $doc.Close($false)
        "$pdf : $pages pages"
    }
} finally { $word.Quit() }
& $ToolPy -c "
import fitz, os
for pdf in (r'$CV\work\report\CSE437_P5_IEEE_Report.word.pdf',):
    d = fitz.open(pdf); out = os.path.join(os.environ.get('TEMP', '.'), 'cse437_report_pages')
    os.makedirs(out, exist_ok=True)
    for i, p in enumerate(d): p.get_pixmap(dpi=80).save(os.path.join(out, f'p{i+1}.png'))
    print(pdf, len(d), 'pages rendered')
"
