"""Independently check access to the saved test file. Never read or print its contents."""
import os
import subprocess
from pathlib import Path


def private_to_owner(path):
    if os.name != "nt":
        return path.stat().st_mode & 0o777 == 0o600
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = """
        $ErrorActionPreference = 'Stop'
        # Read directly via .NET Framework. A pwsh runner's PSModulePath can shadow Windows
        # PowerShell's Microsoft.PowerShell.Security module and prevent Get-Acl from loading.
        $acl = [System.IO.File]::GetAccessControl($env:S_TRANSLATOR_TEST_PATH)
        $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User
        $rules = $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])
        if (-not $acl.AreAccessRulesProtected -or $rules.Count -ne 1 -or
            $rules[0].IdentityReference.Value -ne $sid.Value -or $rules[0].AccessControlType -ne 'Allow' -or
            $rules[0].FileSystemRights -ne 'FullControl') { exit 1 }
    """
    result = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command", script],
                            env={**os.environ, "S_TRANSLATOR_TEST_PATH": str(path.resolve())}, timeout=30)
    return result.returncode == 0
