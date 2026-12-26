$ErrorActionPreference = 'Stop'
$out = Split-Path $PSScriptRoot -Parent
$data = Get-Content (Join-Path $PSScriptRoot 'deck.json') -Raw -Encoding UTF8 | ConvertFrom-Json
function RGB([string]$hex) { return [int]::Parse($hex.Substring(0,2),'HexNumber') + 256*[int]::Parse($hex.Substring(2,2),'HexNumber') + 65536*[int]::Parse($hex.Substring(4,2),'HexNumber') }
function Txt($slide,$t,$x,$y,$w,$h,$size=22,$color='24384A',$bold=$false,$name='Body') {
 $sh=$slide.Shapes.AddTextbox(1,[single]$x,[single]$y,[single]$w,[single]$h)
 $sh.Name=$name
 $sh.TextFrame.MarginLeft=0; $sh.TextFrame.MarginRight=0; $sh.TextFrame.MarginTop=0; $sh.TextFrame.MarginBottom=0
 $sh.TextFrame.WordWrap=-1; $sh.TextFrame.AutoSize=0
 $tr=$sh.TextFrame.TextRange; $tr.Text=[string]$t; $tr.Font.Name='Arial';$tr.Font.Size=$size;$tr.Font.Color.RGB=(RGB $color);$tr.Font.Bold= [int]$(if($bold){-1}else{0})
 $tr.ParagraphFormat.SpaceAfter=4
 $sh.TextFrame2.AutoSize=0
 $sh.TextFrame2.WordWrap=-1
 $sh.Width=[single]$w; $sh.Height=[single]$h
 return $sh
}
$ppt=New-Object -ComObject PowerPoint.Application
$ppt.Visible=-1
$pres=$ppt.Presentations.Add(-1)
$pres.PageSetup.SlideWidth=960;$pres.PageSetup.SlideHeight=540
$master=$pres.SlideMaster
$master.Background.Fill.ForeColor.RGB=(RGB 'FFFFFF')
$rule=$master.Shapes.AddShape(1,40,118,880,2);$rule.Fill.ForeColor.RGB=(RGB '087D8B');$rule.Line.Visible=0
$issues=New-Object System.Collections.Generic.List[object]
foreach($s in $data) {
 $slide=$pres.Slides.Add($pres.Slides.Count+1,12)
 $slide.FollowMasterBackground=-1
 $slide.DisplayMasterShapes=-1
 if($s.cover){$slide.DisplayMasterShapes=0}
 [void](Txt $slide $s.title 40 30 880 48 30 '173B50' $true 'Title')
 [void](Txt $slide $s.sub 40 84 880 44 20 '536879' $false 'Subtitle')
 foreach($it in $s.items) {
  if($it.type -eq 'text'){[void](Txt $slide $it.text $it.x $it.y $it.w $it.h $it.size $it.color $it.bold)}
  elseif($it.type -eq 'box'){
   $sh=$slide.Shapes.AddShape(1,$it.x,$it.y,$it.w,$it.h);$sh.Fill.ForeColor.RGB=(RGB $it.color);$sh.Line.Visible=0
   [void](Txt $slide $it.text ($it.x+13) ($it.y+12) ($it.w-26) ($it.h-20) 23 '173B50' $true)
  }
  elseif($it.type -eq 'table'){
   $sh=$slide.Shapes.AddTable($it.rows.Count+1,$it.headers.Count,$it.x,$it.y,$it.w,$it.h);$tb=$sh.Table
   if($it.widths){for($j=1;$j -le $it.headers.Count;$j++){$tb.Columns.Item($j).Width=[single]$it.widths[$j-1]}}
   for($r=1;$r -le $it.rows.Count+1;$r++) {for($c=1;$c -le $it.headers.Count;$c++){
    $cell=$tb.Cell($r,$c).Shape;$cell.TextFrame.MarginLeft=9;$cell.TextFrame.MarginRight=7;$cell.TextFrame.MarginTop=7;$cell.TextFrame.MarginBottom=5
    $cell.TextFrame.VerticalAnchor=3
    $tr=$cell.TextFrame.TextRange
    if($r -eq 1){$tr.Text=[string]$it.headers[$c-1];$cell.Fill.ForeColor.RGB=(RGB '173B50');$tr.Font.Color.RGB=(RGB 'FFFFFF');$tr.Font.Bold=-1;$tr.Font.Size=19}
    else {$tr.Text=[string]$it.rows[$r-2][$c-1];$cell.Fill.ForeColor.RGB=(RGB $(if($r%2 -eq 0){'EDF3F6'}else{'F8FAFB'}));$tr.Font.Color.RGB=(RGB '24384A');$tr.Font.Size=20}
    $tr.Font.Name='Arial';$tr.ParagraphFormat.SpaceAfter=0
    for($b=1;$b -le 4;$b++){$tb.Cell($r,$c).Borders.Item($b).ForeColor.RGB=(RGB 'FFFFFF')}
   }}
  }
  elseif($it.type -eq 'chart'){
   [void](Txt $slide $it.title $it.x ($it.y-6) $it.w 30 21 '173B50' $true 'Panel heading')
   $ph=Txt $slide ('CHART_PLACEHOLDER_'+[string]$s.number) $it.x ($it.y+30) $it.w ($it.h-30) 12

  }
 }
 [void](Txt $slide $s.source 40 502 830 30 10 '657987' $false 'Source')
 if(-not $s.cover){[void](Txt $slide ([string]$s.number) 889 502 30 22 12 '536879' $false 'Slide number')}
 $body=$null
 foreach($p in $slide.NotesPage.Shapes){if($p.Type -eq 14 -and $p.PlaceholderFormat.Type -eq 2){$body=$p}}
 if($null -eq $body){$body=$slide.NotesPage.Shapes.AddTextbox(1,30,100,600,400)}
 $body.TextFrame.TextRange.Text="Notes`r"+($s.notes -join "`r")+"`r`r`rSources`r"+($s.sources -join "`r")
 $nr=$body.TextFrame.TextRange;$nr.Font.Name='Arial';$nr.Font.Size=12
 for($p=1;$p -le $nr.Paragraphs().Count;$p++){
  $pr=$nr.Paragraphs($p);$v=$pr.Text.Trim()
  if($v -eq 'Notes' -or $v -eq 'Sources'){$pr.Font.Bold=-1;$pr.ParagraphFormat.Bullet.Visible=0}
  elseif($v){$pr.ParagraphFormat.Bullet.Visible=-1}
 }
 foreach($sh in $slide.Shapes){
  if($sh.HasTextFrame -and $sh.TextFrame.HasText){
   if($sh.TextFrame.TextRange.BoundHeight -gt $sh.Height+3){$issues.Add(@{slide=$s.number;name=$sh.Name;issue='text overflow';height=$sh.Height;bound=$sh.TextFrame.TextRange.BoundHeight})}
  }
 }
 Write-Output "Built slide $($s.number)"
}
$file=Join-Path $out 'NHANES_IFLS5_bao_cao.pptx'
$pres.SaveAs($file,24)
$pres.Close();$ppt.Quit()
