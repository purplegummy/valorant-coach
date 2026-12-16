param([switch]$TestSave)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$folder = Join-Path $PSScriptRoot '..\data\grid'
$dest = [IO.Path]::GetFullPath((Join-Path $folder 'key.dpapi'))
if ($TestSave) { $dest += '.test' }
if (Test-Path -LiteralPath $dest) { throw 'GRID credential already exists.' }
[void][System.IO.Directory]::CreateDirectory($folder)
$form = New-Object System.Windows.Forms.Form
$form.Text = 'GRID API key - local setup'
$form.ClientSize = New-Object System.Drawing.Size(490,168)
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$form.TopMost = $true
$label = New-Object System.Windows.Forms.Label
$label.SetBounds(20,18,450,38)
$label.Text = "Paste your GRID API key here. It will be encrypted for this Windows user. No key is sent to chat."
$inputBox = New-Object System.Windows.Forms.TextBox
$inputBox.SetBounds(20,65,450,28)
$inputBox.UseSystemPasswordChar = $true
$save = New-Object System.Windows.Forms.Button
$save.SetBounds(306,111,164,36)
$save.Text = 'Save encrypted key'
$save.Enabled = $false
$inputBox.Add_TextChanged({$save.Enabled = $inputBox.Text.Trim().Length -gt 0})
$storeKey = {
    if ($inputBox.Text.Trim() -match '\s') {
        $label.Text = 'Paste only the key, without spaces.'
        return
    }
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($inputBox.Text.Trim())
        $sealedKey = [System.Security.Cryptography.ProtectedData]::Protect($bytes,$null,'CurrentUser')
        [System.IO.File]::WriteAllBytes($dest,$sealedKey)
        $inputBox.Clear()
        $form.Close()
    } catch {
        $label.Text = 'Save error: ' + $_.Exception.GetType().Name
        if ($TestSave) { Write-Output $_.Exception.Message }
    }
}
$save.Add_Click($storeKey)
$form.AcceptButton = $save
$form.Controls.AddRange(@($label,$inputBox,$save))
if ($TestSave) {
    $inputBox.Text='dummy'
    & $storeKey
    if (!(Test-Path -LiteralPath $dest)) { throw $label.Text }
    $decoded=[System.Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes($dest),$null,'CurrentUser')
    if ([Text.Encoding]::UTF8.GetString($decoded) -eq 'dummy') { Write-Output 'Test passed' }
    exit
}
$form.Add_Shown({$form.Activate();$inputBox.Focus()})
[void]$form.ShowDialog()
$form.Dispose()
