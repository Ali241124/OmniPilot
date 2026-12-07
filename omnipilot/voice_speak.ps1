# OmniPilot voice output — Windows SAPI text to speech.
# The text is passed in a UTF-8 file so quotes/apostrophes never break it.
param([Parameter(Mandatory=$true)][string]$TextFile)
Add-Type -AssemblyName System.Speech
$text = Get-Content -Raw -Encoding UTF8 -LiteralPath $TextFile
if (-not $text) { exit 0 }
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = 1
try { $synth.Speak($text) } finally { $synth.Dispose() }
