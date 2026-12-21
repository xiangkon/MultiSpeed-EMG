"""Run RawSAT and its input-aligned ULTra model comparisons."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from src.ultra_speed_decoding.raw_sat_study import CONFIG, study
from src.ultra_speed_decoding.raw_sat import BRANCH_COMPARISON_VARIANTS, CAPACITY_VARIANTS, NORMALIZED_COMPONENT_VARIANTS
from src.ultra_speed_decoding.raw_waveform_controls import WAVEFORM_MODELS


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--workers',type=int,choices=range(1,7),default=3)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--loss',choices=('mse','l4'),default='mse')
    parser.add_argument('--input',choices=('raw','td'),default='raw')
    parser.add_argument('--waveform-model',choices=WAVEFORM_MODELS)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--ablation',choices=('single_scale','lstm','single_scale_lstm'))
    comparison.add_argument('--capacity',choices=CAPACITY_VARIANTS)
    comparison.add_argument('--branch-comparison',choices=BRANCH_COMPARISON_VARIANTS)
    comparison.add_argument('--trial-loss',choices=('slow_weighted_mse','scale_normalized_mse','guarded_slow_mse'))
    comparison.add_argument('--normalized-component',choices=NORMALIZED_COMPONENT_VARIANTS)
    comparison.add_argument('--complete-single-scale',choices=('mse','normalized'),
                            help='Complete the five-seed single-scale Transformer comparison')
    sweep_config = CONFIG.with_name('raw_sat_single_scale_loss_sweep.json')
    sweep_losses = json.loads(sweep_config.read_text(encoding='utf-8'))['trial_losses']
    comparison.add_argument('--single-scale-loss', choices=sweep_losses,
                            help='Evaluate one five-seed mixed-training loss on single-scale Transformer')
    structured_config = CONFIG.with_name('raw_sat_single_scale_structured_losses.json')
    structured_losses = json.loads(structured_config.read_text(encoding='utf-8'))['trial_losses']
    comparison.add_argument('--structured-single-scale-loss', choices=structured_losses,
                            help='Evaluate one structured objective or its matched snippet control')
    parser.add_argument('--trial-model',choices=('raw_sat','cnn_lstm','inception_lstm_5'))
    parser.add_argument('--full-matrix',action='store_true',help='Complete the full RawSAT scale-normalized matrix')
    parser.add_argument('--all-subjects',action='store_true',help='Expand a RawSAT ablation to the full cohort')
    args = parser.parse_args()
    if Path(args.run_id).name!=args.run_id:
        parser.error('run_id must be a directory name')
    if args.all_subjects and not args.ablation:
        parser.error('--all-subjects requires --ablation')
    if bool(args.trial_loss)!=bool(args.trial_model):
        parser.error('--trial-loss and --trial-model must be given together')
    if args.full_matrix and (args.trial_model,args.trial_loss)!=('raw_sat','scale_normalized_mse'):
        parser.error('--full-matrix requires RawSAT with scale_normalized_mse')
    if args.single_scale_loss or args.structured_single_scale_loss:
        if args.waveform_model or args.input!='raw' or args.loss!='mse' or args.trial_model:
            parser.error('The single-scale loss comparison fixes the original raw waveform architecture')
        config = structured_config if args.structured_single_scale_loss else sweep_config
        args.ablation = 'single_scale'
        args.trial_model = 'raw_sat'
        args.trial_loss = args.structured_single_scale_loss or args.single_scale_loss
    elif args.complete_single_scale:
        if args.waveform_model or args.input!='raw' or args.loss!='mse':
            parser.error('Single-scale completion uses the original RawSAT waveform input')
        config = CONFIG.with_name(f'raw_sat_single_scale_five_{args.complete_single_scale}.json')
        args.ablation = 'single_scale'
        if args.complete_single_scale=='normalized':
            args.trial_model, args.trial_loss = 'raw_sat','scale_normalized_mse'
    elif args.normalized_component:
        if args.waveform_model or args.input!='raw' or args.loss!='mse':
            parser.error('Normalized component ablations use the original RawSAT waveform input')
        config = CONFIG.with_name('raw_sat_normalized_components.json')
        args.trial_model, args.trial_loss = 'raw_sat','scale_normalized_mse'
    elif args.trial_loss:
        if args.waveform_model or args.input!='raw' or args.loss!='mse':
            parser.error('Trial loss comparisons use the original waveform input')
        config = CONFIG.with_name('raw_sat_scale_normalized_matrix.json' if args.full_matrix else 'raw_sat_trial_losses.json')
    elif args.branch_comparison:
        if args.waveform_model or args.input!='raw' or args.loss!='mse':
            parser.error('RawSAT branch comparisons use the original waveform input and MSE')
        config = CONFIG.with_name('raw_sat_branch_comparison.json')
    elif args.capacity:
        if args.waveform_model or args.input!='raw' or args.loss!='mse':
            parser.error('RawSAT capacity experiments use the original waveform input and MSE')
        config = CONFIG.with_name('raw_sat_capacity.json')
    elif args.ablation:
        if args.waveform_model or args.input!='raw' or args.loss!='mse':
            parser.error('RawSAT ablations use the original waveform input and MSE')
        config = CONFIG.with_name('raw_sat_component_full.json' if args.all_subjects else 'raw_sat_component_pilot.json')
    elif args.waveform_model:
        if args.input!='raw' or args.loss!='mse':
            parser.error('Waveform controls use raw input and MSE')
        config = CONFIG.with_name('raw_waveform_controls.json')
    elif args.input=='td':
        if args.loss!='mse':
            parser.error('The TD-SAT protocol uses MSE')
        config = CONFIG.with_name('td_sat_matrix.json')
    else:
        config = CONFIG if args.loss=='mse' else CONFIG.with_name('raw_sat_l4_matrix.json')
    study(args.run_id,args.workers,check=args.check,config=config,waveform_model=args.waveform_model,
          ablation=args.normalized_component or args.branch_comparison or args.capacity or args.ablation,
          trial_model=args.trial_model,trial_loss_name=args.trial_loss)
