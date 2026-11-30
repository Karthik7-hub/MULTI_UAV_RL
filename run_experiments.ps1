# Navigation-Only Multi-UAV Experiment Pipeline (Windows PowerShell)
param(
    [int]$Episodes = 1000,
    [int]$TotalEnvSteps = 120000,
    [int]$EvalEpisodes = 20,
    [int[]]$Seeds = @(42, 101, 202),
    [string]$Device = "auto",
    [string]$OutputDir = "results/nav_only"
)

$ErrorActionPreference = "Stop"
$Py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

Write-Host "=== 1. Unit & Integrity Test Suite ==="
& $Py -m pytest -v

foreach ($Seed in $Seeds) {
    Write-Host "=== 2. Train All MARL Variants (seed=$Seed, budget=$TotalEnvSteps env steps) ==="
    & $Py train.py --algo mappo --policy hpa_residual --preset benchmark --episodes $Episodes --total_env_steps $TotalEnvSteps --seed $Seed --output_dir $OutputDir --device $Device
    & $Py train.py --algo mappo --policy astar_residual --preset benchmark --episodes $Episodes --total_env_steps $TotalEnvSteps --seed $Seed --output_dir $OutputDir --device $Device
    & $Py train.py --algo mappo --policy pure --preset benchmark --episodes $Episodes --total_env_steps $TotalEnvSteps --seed $Seed --output_dir $OutputDir --device $Device
    & $Py train.py --algo ippo --policy pure --preset benchmark --episodes $Episodes --total_env_steps $TotalEnvSteps --seed $Seed --output_dir $OutputDir --device $Device
    & $Py train.py --algo cppo --policy pure --preset benchmark --episodes $Episodes --total_env_steps $TotalEnvSteps --seed $Seed --output_dir $OutputDir --device $Device
    & $Py train.py --algo maddpg --policy pure --preset benchmark --episodes $Episodes --total_env_steps $TotalEnvSteps --seed $Seed --output_dir $OutputDir --device $Device
}

$PrimarySeed = $Seeds[0]
Write-Host "=== 3. Fair All-Method Diverse & Held-Out Benchmark ($EvalEpisodes episodes) ==="
$CkptHpa = "$OutputDir/checkpoints/mappo_hpa_residual_benchmark_s$PrimarySeed/best_model.pt"
$CkptAstar = "$OutputDir/checkpoints/mappo_astar_residual_benchmark_s$PrimarySeed/best_model.pt"
$CkptPure = "$OutputDir/checkpoints/mappo_pure_benchmark_s$PrimarySeed/best_model.pt"
$CkptIppo = "$OutputDir/checkpoints/ippo_pure_benchmark_s$PrimarySeed/best_model.pt"
$CkptCppo = "$OutputDir/checkpoints/cppo_pure_benchmark_s$PrimarySeed/best_model.pt"
$CkptMaddpg = "$OutputDir/checkpoints/maddpg_pure_benchmark_s$PrimarySeed/best_model.pt"

& $Py evaluate.py --methods astar hpa astar_orca rrt_star sapf mappo_pure ippo maddpg cppo astar_mappo hpa_mappo `
    --preset benchmark --scenario_mode diverse --num_episodes $EvalEpisodes `
    --ckpt_hpa_mappo $CkptHpa --ckpt_astar_mappo $CkptAstar --ckpt_mappo_pure $CkptPure `
    --ckpt_ippo $CkptIppo --ckpt_cppo $CkptCppo --ckpt_maddpg $CkptMaddpg `
    --output_dir $OutputDir --device $Device

Write-Host "=== 4. Multi-Scenario Scaling (Including Held-Out Topologies) & Plots ==="
& $Py run_navigation_experiments.py `
    --presets benchmark metropolis chokepoint canyon maze spheres heldout_archipelago heldout_gauntlet `
    --methods astar hpa astar_orca mappo_pure ippo maddpg cppo astar_mappo hpa_mappo `
    --scenario_mode diverse --num_episodes 6 `
    --ckpt_hpa_mappo $CkptHpa --ckpt_astar_mappo $CkptAstar --ckpt_mappo_pure $CkptPure `
    --ckpt_ippo $CkptIppo --ckpt_cppo $CkptCppo --ckpt_maddpg $CkptMaddpg `
    --output_dir $OutputDir --device $Device --generate_plots --pdf
