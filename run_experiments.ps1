# Navigation-Only Multi-UAV Experiment Pipeline (Windows PowerShell)
param(
    [int]$Episodes = 1000,
    [int]$EvalEpisodes = 20,
    [int]$Seed = 42,
    [string]$Device = "auto",
    [string]$OutputDir = "results/nav_only"
)

$ErrorActionPreference = "Stop"
$Py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

Write-Host "=== 1. Unit & Integrity Test Suite ==="
& $Py -m pytest -v

Write-Host "=== 2. Train Primary MARL Models ($Episodes episodes) ==="
& $Py train.py --algo mappo --policy hpa_residual --preset benchmark --episodes $Episodes --seed $Seed --output_dir $OutputDir --device $Device
& $Py train.py --algo mappo --policy pure --preset benchmark --episodes $Episodes --seed $Seed --output_dir $OutputDir --device $Device
& $Py train.py --algo ippo --policy pure --preset benchmark --episodes $Episodes --seed $Seed --output_dir $OutputDir --device $Device

Write-Host "=== 3. Fair 6-Method Evaluation ($EvalEpisodes held-out seeds) ==="
$CkptHpa = "$OutputDir/checkpoints/mappo_hpa_residual_benchmark_s$Seed/best_model.pt"
$CkptPure = "$OutputDir/checkpoints/mappo_pure_benchmark_s$Seed/best_model.pt"
$CkptIppo = "$OutputDir/checkpoints/ippo_pure_benchmark_s$Seed/best_model.pt"

& $Py evaluate.py --preset benchmark --num_episodes $EvalEpisodes `
    --ckpt_hpa_mappo $CkptHpa --ckpt_mappo_pure $CkptPure --ckpt_ippo $CkptIppo `
    --output_dir $OutputDir --device $Device

Write-Host "=== 4. Multi-Scenario Planner Scaling & Fresh Plots ==="
& $Py run_navigation_experiments.py --presets benchmark metropolis chokepoint canyon maze spheres --num_episodes 5 --output_dir $OutputDir --device $Device
& $Py generate_publication_plots.py --results_dir $OutputDir
