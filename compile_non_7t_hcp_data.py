import json
import os
import nibabel as nib
import numpy as np
import h5py

import csv
import pandas as pd

import argparse
from dotenv import load_dotenv

from multiprocessing import Pool

tasks = {'rfMRI_REST1_7T_PA': 'Atlas_MSMAll_hp2000_clean',
        'rfMRI_REST2_7T_AP': 'Atlas_MSMAll_hp2000_clean',
        'rfMRI_REST3_7T_PA': 'Atlas_MSMAll_hp2000_clean',
        'rfMRI_REST4_7T_AP': 'Atlas_MSMAll_hp2000_clean',
        'tfMRI_EMOTION': 'hp200_s2_level2_MSMAll',
        'tfMRI_GAMBLING': 'hp200_s2_level2_MSMAll',
        'tfMRI_LANGUAGE': 'hp200_s2_level2_MSMAll',
        'tfMRI_MOTOR': 'hp200_s2_level2_MSMAll',
        'tfMRI_RELATIONAL': 'hp200_s2_level2_MSMAll',
        'tfMRI_SOCIAL': 'hp200_s2_level2_MSMAll',
        'tfMRI_WM': 'hp200_s2_level2_MSMAll',
        'tfMRI_MOVIE1_7T_AP': 'Atlas_MSMAll_hp2000_clean',
        'tfMRI_MOVIE2_7T_PA': 'Atlas_MSMAll_hp2000_clean',
        'tfMRI_MOVIE3_7T_PA': 'Atlas_MSMAll_hp2000_clean',
        'tfMRI_MOVIE4_7T_AP': 'Atlas_MSMAll_hp2000_clean'
        }


task_to_names = {
        'rfMRI_REST1_7T_PA': 'rfMRI1',
        'rfMRI_REST2_7T_AP': 'rfMRI2',
        'rfMRI_REST3_7T_PA': 'rfMRI3',
        'rfMRI_REST4_7T_AP': 'rfMRI4',
        'tfMRI_MOVIE1_7T_AP': '7T_MOVIE1_CC1',
        'tfMRI_MOVIE2_7T_PA': '7T_MOVIE2_HO1',
        'tfMRI_MOVIE3_7T_PA': '7T_MOVIE3_CC2',
        'tfMRI_MOVIE4_7T_AP': '7T_MOVIE4_HO2'
    }

movie_h5py_dataset = {
        'tfMRI_MOVIE1_7T_AP': 'MOVIE1_CC1',
        'tfMRI_MOVIE2_7T_PA': 'MOVIE2_HO1',
        'tfMRI_MOVIE3_7T_PA': 'MOVIE3_CC2',
        'tfMRI_MOVIE4_7T_AP': 'MOVIE4_HO2'
    }

task_to_contrast = {
    'tfMRI_WM': {
        '2BK_BODY': '2bkBody_vs_baseline',
        '2BK_FACE': '2bkFace_vs_baseline',
        '2BK_PLACE': '2bkPlace_vs_baseline',
        '2BK_TOOL': '2bkTool_vs_baseline',
        '0BK_BODY': '0bkBody_vs_baseline',
        '0BK_FACE': '0bkFace_vs_baseline',
        '0BK_PLACE': '0bkPlace_vs_baseline',
        '0BK_TOOL': '0bkTool_vs_baseline',
        '2BK': '2bk_vs_baseline',
        '0BK': '0bk_vs_baseline',
        '2BK-0BK': '2bk_vs_0bk',
        'BODY': 'body_vs_baseline',
        'FACE': 'face_vs_baseline',
        'PLACE': 'place_vs_baseline',
        'TOOL': 'tool_vs_baseline',
        'BODY-AVG': 'body_vs_others',
        'FACE-AVG': 'face_vs_others',
        'PLACE-AVG': 'place_vs_others',
        'TOOL-AVG': 'tool_vs_others',
    },
    'tfMRI_SOCIAL': {
        'TOM-RANDOM': 'tom_vs_random',
        'TOM': 'tom_vs_baseline',
        'RANDOM': 'random_vs_baseline'
    },
    'tfMRI_RELATIONAL': {
        'MATCH': 'matching_vs_baseline',
        'REL': 'relational_vs_baseline',
        'REL-MATCH': 'relational_vs_matching'
    },
    'tfMRI_EMOTION': {
        'FACES': 'faces_vs_baseline',
        'SHAPES': 'shapes_vs_baseline',
        'FACES-SHAPES': 'faces_vs_shapes',
    },
    'tfMRI_LANGUAGE': {
        'MATH': 'math_vs_baseline',
        'STORY': 'story_vs_baseline',
        'STORY-MATH': 'story_vs_math'
    },
    'tfMRI_MOTOR': {
        'CUE': 'cue_vs_baseline',
        'CUE-AVG': 'cue_vs_others',
        'AVG': 'motor_avg',
        'LF': 'lf_vs_baseline',
        'LH': 'lh_vs_baseline',
        'RF': 'rf_vs_baseline',
        'RH': 'rh_vs_baseline',
        'T': 't_vs_baseline',
        'LF-AVG': 'lf_vs_others',
        'LH-AVG': 'lh_vs_others',
        'RF-AVG': 'rf_vs_others',
        'RH-AVG': 'rh_vs_others',
        'T-AVG': 't_vs_others'
    },
    'tfMRI_GAMBLING': {
        'PUNISH': 'punish_vs_baseline',
        'REWARD': 'reward_vs_baseline',
        'REWARD-PUNISH': 'reward_vs_punish'
    }
}


output_dir = None
base_dir = None
processing_dir = None

def run_compile_subject(subject_id):
    #subject_id_map = {}
    #with open('restricted_subject_id_map.json') as f:
    #  subject_id_map = json.load(f)
    
    # For each subject
    
    print(f"Running {subject_id}")
    #   Need to go into the appropriate HCP folders
    src_folder = os.path.join(base_dir,'HCP1200',subject_id,'MNINonLinear','Results')
    #   For each localizer 
    return_val = 0
    for task in task_to_contrast:
            print(f"Running task {task}")
            task_result_folder = os.path.join(src_folder,task,f"{task}_{tasks[task]}.feat")
            if not os.path.exists(task_result_folder):
                print(f"Subject {subject_id} lacks {task} subfolders")
                continue
            return_val+=1
            contrast_file = os.path.join(task_result_folder,'Contrasts.txt')
            p = tasks[task].split('_')
            cifti_file = os.path.join(task_result_folder,f"{subject_id}_{task}_{p[2]}_{p[0]}_{p[1]}_{p[3]}.dscalar.nii")
    #     Use Contrast.txt to determine which data from the CIFTI file to get
            with open(contrast_file) as f:
                task_contrasts = f.readlines()
            task_contrasts = [c.strip() for c in task_contrasts]
            task_data = nib.load(cifti_file).get_fdata()
            for contrast in task_to_contrast[task]:
                contrast_idx = task_contrasts.index(contrast)
                #ls hcp1200/HCP1200/100610/MNINonLinear/Results/tfMRI_WM/tfMRI_WM_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/cope10.feat/
                #cope1.dtseries.nii  mean_random_effects_var1.dtseries.nii  tdof_t1.dtseries.nii   zstat1.dtseries.nii
                #tstat1.dtseries.nii varcope1.dtseries.nii  
                cope_folder = os.path.join(task_result_folder,'GrayordinatesStats',f"cope{contrast_idx+1}.feat")
                z_stats = task_data[contrast_idx,:]
                betas = nib.load(os.path.join(cope_folder,'cope1.dtseries.nii')).get_fdata()[0,:]
                dofs = nib.load(os.path.join(cope_folder,'tdof_t1.dtseries.nii')).get_fdata()[0,:]
                t_stats = nib.load(os.path.join(cope_folder,'tstat1.dtseries.nii')).get_fdata()[0,:]
                variances = nib.load(os.path.join(cope_folder,'varcope1.dtseries.nii')).get_fdata()[0,:]
                task_str = task.split('_')[1].lower()
                dst_folder = os.path.join(output_dir,'localizer_responses',subject_id,task_str)
                os.makedirs(dst_folder,exist_ok=True)
                contrast_data = {
                        'z_stats': z_stats,
                        'betas': betas,
                        'dofs': dofs,
                        't_stats': t_stats,
                        'beta_var': variances
                        }
                np.savez(os.path.join(dst_folder,f"{task_to_contrast[task][contrast]}.npz"),**contrast_data)
    return return_val


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="parses arguments for compiling the HCP1200 data that is needed")
    parser.add_argument('--output_dir', default='./hcp1200_non_7t_localizers', type=str)

    args = parser.parse_args()

    #if args.global_z:
    #    output_dir = f"{args.output_dir[:-1]}_global_z" if args.output_dir[-1]=='/' else f"{args.output_dir}_global_z" #linux specific
    #else:
    #assume user naming convention will disambiguate rather than hardcoding
    global output_dir, base_dir, processing_dir
    output_dir = args.output_dir
    base_dir = os.getenv("HCP_1200_BASE_DIR")
    processing_dir = os.getenv('HCP_PROCESSING_DIR')


    with open('hcp_non_7t_subjects.txt') as f:
        subjects = [line.strip() for line in f.readlines()]

    with Pool(processes=64) as pool:
        results = pool.map(run_compile_subject, subjects)
    print(results)

if __name__=='__main__':
    main()
#     Save the data with appropriate name, in new folder with new study subject ids as NumPy files
# With that can then create parcellated versions of each
# Create contrast data files specifying paths to data, groupings (family in our case) and necessary other things

