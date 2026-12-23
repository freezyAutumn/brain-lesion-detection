# Full pipeline, in order. Every step writes to data/, checkpoints/, results/ and report/
# next to src/. Total run time on one RTX 5070 Ti: about 8-10 h (training ~2 h, XAI ~3 h,
# occlusion ablation ~1.5 h).
#
# Raw data locations (defaults in src/config.py):
#   $env:BRATS_DIR  = "D:\BraTS\Task01_BrainTumour"   # MSD Task01, imagesTr/ + labelsTr/
#   $env:MS3SEG_DIR = "D:\MS3SEG"                     # Figshare 30393475
#
# To run only part of it, copy the lines you need; each step only needs the files the
# earlier steps wrote.
$ErrorActionPreference = "Continue"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$root = $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$logs = Join-Path $root "logs"
New-Item -ItemType Directory -Force $logs | Out-Null
Set-Location (Join-Path $root "src")

function Invoke-Step($log, [string[]]$cmd, $variant = "base") {
    $env:BL_VARIANT = $variant
    Write-Host "[$variant] python $($cmd -join ' ')"
    & $py @cmd *>> (Join-Path $logs $log)
}

# ---------------------------------------------------------------- 1 preprocessing
Invoke-Step prep.log    @("preprocess.py")                                  # BraTS, 25% filter, resize
Invoke-Step prep.log    @("preprocess.py") crop                             # BraTS, tight crop
Invoke-Step prep.log    @("preprocess.py", "--meta-only") frac10            # BraTS, 10% filter
Invoke-Step prep.log    @("preprocess_ms.py") ms                            # MS3SEG, resize
Invoke-Step prep.log    @("preprocess_ms.py") ms_crop                       # MS3SEG, tight crop

# ---------------------------------------------------------------- 2 training (best validation AUC kept)
foreach ($m in "resnet18", "densenet121", "convnext_tiny") { Invoke-Step train.log @("train.py", "--model", $m) }
foreach ($c in @(@("0", "flair"), @("1", "t1gd"), @("2", "t2w"))) {     # single-sequence ablation
    Invoke-Step train.log @("train.py", "--model", "resnet18", "--channels", $c[0], "--tag", $c[1])
}
Invoke-Step train.log @("train.py", "--model", "vit_tiny", "--epochs", "15", "--lr", "1e-4")   # attention-map control
foreach ($v in "crop", "frac10") { Invoke-Step train.log @("train.py", "--model", "densenet121") $v }
Invoke-Step train.log @("train.py", "--model", "densenet121") ms
Invoke-Step train.log @("train.py", "--model", "resnet18") ms
Invoke-Step train.log @("train.py", "--model", "densenet121") ms_crop

# ---------------------------------------------------------------- 3 test evaluation (threshold = best F1 on validation)
Invoke-Step eval.log @("evaluate.py", "resnet18", "densenet121", "convnext_tiny")
Invoke-Step eval.log @("evaluate.py", "resnet18_flair", "resnet18_t1gd", "resnet18_t2w")
Invoke-Step eval.log @("evaluate.py", "vit_tiny")
foreach ($v in "crop", "frac10", "ms_crop") { Invoke-Step eval.log @("evaluate.py", "densenet121") $v }
Invoke-Step eval.log @("evaluate.py", "densenet121") ms
Invoke-Step eval.log @("evaluate.py", "resnet18") ms

# ---------------------------------------------------------------- 4 explanations (one process per model frees GPU memory)
foreach ($m in "resnet18", "densenet121", "convnext_tiny") { Invoke-Step xai.log @("xai.py", $m) }
Invoke-Step xai.log @("xai_regions.py", "convnext_tiny", "densenet121", "resnet18")   # WT/TC/ET, shallow layers
Invoke-Step xai.log @("xai_regions.py", "densenet121") crop
Invoke-Step xai.log @("xai_regions.py", "densenet121", "resnet18") ms
Invoke-Step xai.log @("xai_regions.py", "densenet121") ms_crop
Invoke-Step xai.log @("vit_rollout.py")                                              # ViT attention rollout
Invoke-Step xai.log @("occlusion.py", "densenet121")                                 # occlusion, 2 patch sizes
Invoke-Step xai.log @("occlusion_ablation.py", "densenet121", "convnext_tiny")       # shape / stride / fill
Invoke-Step xai.log @("ms_ventricle_energy.py") ms                                   # where the MS heat goes

# ---------------------------------------------------------------- 5 metrics, statistics, figures
Invoke-Step stats.log @("metrics_extra.py")      # unbalanced-data metrics, slice-position control
Invoke-Step stats.log @("stats.py")              # bootstrap CI, DeLong, McNemar, Wilcoxon, Spearman
Invoke-Step stats.log @("qualitative.py")        # zoom-in panels vs manual segmentation
Invoke-Step stats.log @("figures_v3.py")         # figures 1-4, PNG 300 dpi + PDF

# ---------------------------------------------------------------- 6 slide decks (each builds on the previous one)
foreach ($s in "make_report.py", "make_report_v2.py", "make_report_final.py", "make_report_short.py", "make_report_week.py") {
    Invoke-Step report.log @($s)
}
Remove-Item Env:BL_VARIANT
"PIPELINE DONE"
