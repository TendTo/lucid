# Run the checks to perform before a commit.
# Any argument is passed to bazel, e.g., --enable_gurobi_build=False if Gurobi is not installed.
# All the steps are always run. If any of them fails, the script lists them and exits with a non-zero status.
$python_version = if ($env:PYTHON_VERSION) { $env:PYTHON_VERSION } else { "3.13" }
$extra_args = $args
$failed_steps = [System.Collections.Generic.List[string]]::new()

# Run bazel with the given arguments, keeping track of the command if it fails
function Invoke-Bazel([string[]]$bazel_args) {
    $global:LASTEXITCODE = 1  # Make sure the step is considered failed if bazel cannot be started
    bazel @bazel_args
    if ($LASTEXITCODE -ne 0) { $failed_steps.Add("bazel $bazel_args") }
}

Invoke-Bazel (@("build", "--config=dbg") + $extra_args + "//lucid:lucid_bin")
Invoke-Bazel (@("test", "--config=dbg", "--build_tests_only") + $extra_args + "//lucid/...")
Invoke-Bazel (@("test", "--config=dbg") + $extra_args + "//tests/unit/...")
Invoke-Bazel (@("build", "--config=dbg", "--config=dwyu") + $extra_args + "//lucid")
Invoke-Bazel (@("test", "--config=py", "--python_version=$python_version") + $extra_args + "//tests/bindings/pylucid/...")

if ($failed_steps.Count -gt 0) {
    Write-Host "$($failed_steps.Count) step(s) failed:"
    $failed_steps | ForEach-Object { Write-Host "  $_" }
    exit 1
}
Write-Host "All steps passed"
exit 0
