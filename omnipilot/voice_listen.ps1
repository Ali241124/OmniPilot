# OmniPilot voice input — offline Windows SAPI dictation.
# Prints "READY" once the microphone is open, then one line per phrase:
#   <confidence>|<recognised text>
Add-Type -AssemblyName System.Speech
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)

$engine = $null
try {
    $engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine
    $engine.SetInputToDefaultAudioDevice()
} catch {
    Write-Output ("ERROR: microphone unavailable: " + $_.Exception.Message)
    exit 2
}

$grammar = New-Object System.Speech.Recognition.DictationGrammar
$engine.LoadGrammar($grammar)
# Short phrases should still be recognised promptly.
$engine.Initialize()
Write-Output "READY"
[Console]::Out.Flush()

while ($true) {
    try {
        $result = $engine.Recognize()
        if ($result -ne $null) {
            $text = $result.Text
            $conf = [math]::Round($result.Confidence, 2)
            if ($text -and $text.Trim().Length -gt 0) {
                Write-Output ("{0}|{1}" -f $conf, $text)
                [Console]::Out.Flush()
            }
        }
    } catch {
        Write-Output ("ERROR: " + $_.Exception.Message)
        [Console]::Out.Flush()
        Start-Sleep -Milliseconds 750
    }
}
