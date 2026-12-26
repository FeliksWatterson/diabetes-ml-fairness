$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.IO.Compression
function Normalize-Zip([byte[]]$bytes) {
 $inputStream=New-Object IO.MemoryStream(,$bytes)
 $inputZip=New-Object IO.Compression.ZipArchive($inputStream,[IO.Compression.ZipArchiveMode]::Read)
 $outputStream=New-Object IO.MemoryStream
 $outputZip=New-Object IO.Compression.ZipArchive($outputStream,[IO.Compression.ZipArchiveMode]::Create,$true)
 foreach($entry in $inputZip.Entries){
  $name=$entry.FullName.Replace('\','/')
  $buffer=New-Object IO.MemoryStream
  $reader=$entry.Open();$reader.CopyTo($buffer);$reader.Dispose()
  [byte[]]$content=$buffer.ToArray();$buffer.Dispose()
  if($name.EndsWith('.xlsx')){$content=Normalize-Zip $content}
  $newEntry=$outputZip.CreateEntry($name,[IO.Compression.CompressionLevel]::Optimal)
  $writer=$newEntry.Open();$writer.Write($content,0,$content.Length);$writer.Dispose()
 }
 $outputZip.Dispose();$inputZip.Dispose();$inputStream.Dispose()
 [byte[]]$result=$outputStream.ToArray();$outputStream.Dispose()
 return ,$result
}
$file=Join-Path (Split-Path $PSScriptRoot -Parent) 'NHANES_IFLS5_bao_cao_editable.pptx'
[byte[]]$result=Normalize-Zip ([IO.File]::ReadAllBytes($file))
[IO.File]::WriteAllBytes($file,$result)
Write-Output 'Normalized OOXML package paths, including embedded workbooks'
