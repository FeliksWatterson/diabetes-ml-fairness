$ErrorActionPreference='Stop'
$out=Split-Path $PSScriptRoot -Parent
$ppt=New-Object -ComObject PowerPoint.Application
$ppt.Visible=-1
$pres=$ppt.Presentations.Open((Join-Path $out 'NHANES_IFLS5_bao_cao_editable.pptx'),0,0,-1)
$pres.Save()
$pres.SaveAs((Join-Path $out 'NHANES_IFLS5_bao_cao.pdf'),32)
$renders=Join-Path $PSScriptRoot 'render'
New-Item -ItemType Directory -Force $renders|Out-Null
$issues=New-Object System.Collections.Generic.List[object]
foreach($sl in $pres.Slides){
 $sl.Export((Join-Path $renders ('slide_{0:D2}.png' -f $sl.SlideIndex)),'PNG',1600,900)
 foreach($sh in $sl.Shapes){
  if($sh.HasTextFrame -and $sh.TextFrame.HasText){if($sh.TextFrame.TextRange.BoundHeight -gt $sh.Height+3){$issues.Add(@{slide=$sl.SlideIndex;name=$sh.Name;text=$sh.TextFrame.TextRange.Text;height=$sh.Height;bound=$sh.TextFrame.TextRange.BoundHeight})}}
  if($sh.HasTable){for($r=1;$r -le $sh.Table.Rows.Count;$r++){for($c=1;$c -le $sh.Table.Columns.Count;$c++){
    $cell=$sh.Table.Cell($r,$c).Shape
    if($cell.TextFrame.TextRange.BoundHeight -gt $cell.Height-$cell.TextFrame.MarginTop-$cell.TextFrame.MarginBottom+3){$issues.Add(@{slide=$sl.SlideIndex;row=$r;col=$c;text=$cell.TextFrame.TextRange.Text;issue='table overflow'})}
  }}}
 }
}
@{slides=$pres.Slides.Count;issues=@($issues.ToArray())}|ConvertTo-Json -Depth 8|Set-Content (Join-Path $PSScriptRoot 'layout_issues.json') -Encoding utf8
$pres.Close();$ppt.Quit()
Write-Output "Exported 28 slides and PDF; issues: $($issues.Count)"
