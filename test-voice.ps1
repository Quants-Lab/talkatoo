# Produce an offline microphone substitute using the installed Windows voice.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$folder = Join-Path $PSScriptRoot 'scratch'
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voice.SetOutputToWaveFile((Join-Path $folder 'test-input.wav'))
    $voice.Speak("Hey, how's it going? I just got back from a trip to Boston. Have you ever been there?")
    $voice.SetOutputToNull()
    $voice.SetOutputToWaveFile((Join-Path $folder 'question.wav'))
    $voice.Speak("I've got a bunch of fresh apples in my kitchen. What could I make with them?")
} finally {
    $voice.Dispose()
}
