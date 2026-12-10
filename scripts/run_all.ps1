param(
    [ValidateSet("smoke", "laptop", "full")]
    [string]$Profile = "smoke",
    [switch]$Mock
)

$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:HF_HUB_DISABLE_XET = "1"
$argsList = @("scripts/run_experiments.py", "--profile", $Profile)
if ($Mock) {
    $argsList += "--mock"
}
python @argsList
