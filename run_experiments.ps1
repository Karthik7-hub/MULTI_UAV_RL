# Navigation-Only Multi-UAV Experiment Pipeline (Windows PowerShell)
param(
    [int]$Episodes = 1000,
    [int]$TotalEnvSteps = 0,
    [int]$EvalEpisodes = 20,
    [int[]]$Seeds = @(42, 101, 202),
    [string]$Device = "auto",
    [string]$OutputDir = "results/nav_only",
    [int]$NumEnvs = 4,
    [int[]]$FleetSizes = @(4, 8, 12)
)

$ErrorActionPreference = "Stop"
$StepArgs = @()
if ($TotalEnvSteps -gt 0) {
    $StepArgs = @("--total_env_steps", "$TotalEnvSteps")
}
$VecBackend = if ($NumEnvs -gt 1) { "subproc" } else { "sync" }
$Py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

Write-Host "=== 1. Unit & Integrity Test Suite ==="
& $Py -m pytest -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

foreach ($NUavs in $FleetSizes) {
    $UavSuffix = if ($NUavs -eq 4) { "" } else { "_n$NUavs" }
    $EvalDir = if ($NUavs -eq 4) { $OutputDir } else { "$OutputDir/fleet_n$NUavs" }

    $CkptsHpa = @()
    $CkptsAstar = @()
    $CkptsPure = @()
    $CkptsIppo = @()
    $CkptsCppo = @()
    $CkptsMaddpg = @()

    foreach ($Seed in $Seeds) {
        $BudgetDesc = if ($TotalEnvSteps -gt 0) { "$TotalEnvSteps env steps" } else { "exact $Episodes completed episodes" }
        Write-Host "=== 2. Train All 6 RL Models (N=$NUavs UAVs, seed=$Seed, budget=$BudgetDesc, num_envs=$NumEnvs) ==="
        & $Py train.py --algo mappo --policy hpa_residual --preset benchmark --num_uavs $NUavs --episodes $Episodes @StepArgs --num_envs $NumEnvs --vec_backend $VecBackend --rollout_steps 160 --seed $Seed --output_dir $OutputDir --device $Device
        & $Py train.py --algo mappo --policy astar_residual --preset benchmark --num_uavs $NUavs --episodes $Episodes @StepArgs --num_envs $NumEnvs --vec_backend $VecBackend --rollout_steps 160 --seed $Seed --output_dir $OutputDir --device $Device
        & $Py train.py --algo mappo --policy pure --preset benchmark --num_uavs $NUavs --episodes $Episodes @StepArgs --num_envs $NumEnvs --vec_backend $VecBackend --rollout_steps 160 --seed $Seed --output_dir $OutputDir --device $Device
        & $Py train.py --algo ippo --policy pure --preset benchmark --num_uavs $NUavs --episodes $Episodes @StepArgs --num_envs $NumEnvs --vec_backend $VecBackend --rollout_steps 160 --seed $Seed --output_dir $OutputDir --device $Device
        & $Py train.py --algo cppo --policy pure --preset benchmark --num_uavs $NUavs --episodes $Episodes @StepArgs --num_envs $NumEnvs --vec_backend $VecBackend --rollout_steps 160 --seed $Seed --output_dir $OutputDir --device $Device
        & $Py train.py --algo maddpg --policy pure --preset benchmark --num_uavs $NUavs --episodes $Episodes @StepArgs --num_envs $NumEnvs --vec_backend $VecBackend --rollout_steps 160 --seed $Seed --output_dir $OutputDir --device $Device

        $CkptsHpa += "$OutputDir/checkpoints/mappo_hpa_residual_benchmark${UavSuffix}_s$Seed/best_model.pt"
        $CkptsAstar += "$OutputDir/checkpoints/mappo_astar_residual_benchmark${UavSuffix}_s$Seed/best_model.pt"
        $CkptsPure += "$OutputDir/checkpoints/mappo_pure_benchmark${UavSuffix}_s$Seed/best_model.pt"
        $CkptsIppo += "$OutputDir/checkpoints/ippo_pure_benchmark${UavSuffix}_s$Seed/best_model.pt"
        $CkptsCppo += "$OutputDir/checkpoints/cppo_pure_benchmark${UavSuffix}_s$Seed/best_model.pt"
        $CkptsMaddpg += "$OutputDir/checkpoints/maddpg_pure_benchmark${UavSuffix}_s$Seed/best_model.pt"
    }

    Write-Host "=== 3. Multi-Seed All-Method Publication Evaluation (N=$NUavs UAVs, $EvalEpisodes episodes/seed) ==="
    & $Py evaluate.py --methods astar hpa astar_orca rrt_star sapf mappo_pure ippo maddpg cppo astar_mappo hpa_mappo `
        --preset benchmark --scenario_mode diverse --num_uavs $NUavs --num_episodes $EvalEpisodes `
        --publication_strict --cache_mode isolated_amortized `
        --ckpt_hpa_mappo @CkptsHpa --ckpt_astar_mappo @CkptsAstar --ckpt_mappo_pure @CkptsPure `
        --ckpt_ippo @CkptsIppo --ckpt_cppo @CkptsCppo --ckpt_maddpg @CkptsMaddpg `
        --output_dir $EvalDir --device $Device

    if ($NUavs -eq 4) {
        Write-Host "=== 4. Full Scenario, Scalability, Ablation & Curated Plots (N=4) ==="
        & $Py run_navigation_experiments.py `
            --all_suites `
            --ablation_scenario_mode crossing `
            --presets benchmark metropolis chokepoint canyon maze spheres heldout_archipelago heldout_gauntlet `
            --methods astar hpa astar_orca rrt_star sapf mappo_pure ippo maddpg cppo astar_mappo hpa_mappo `
            --scenario_mode diverse --num_episodes $EvalEpisodes `
            --publication_strict --cache_mode isolated_amortized `
            --ckpt_hpa_mappo @CkptsHpa --ckpt_astar_mappo @CkptsAstar --ckpt_mappo_pure @CkptsPure `
            --ckpt_ippo @CkptsIppo --ckpt_cppo @CkptsCppo --ckpt_maddpg @CkptsMaddpg `
            --output_dir $OutputDir --device $Device --generate_plots --pdf
    }
}
