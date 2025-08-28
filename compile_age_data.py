import os
import argparse
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import math

def main():
    load_dotenv()

    # example call: python make_datasheets.py --parcellation 4s1056
    parser = argparse.ArgumentParser(description="A simple script for ...")
    parser.add_argument('--subject_data_csv', default='filtered_restricted_subject_data.csv', type=str, help='Path to subject data CSV')
    
    #assumes these two are the same, if not use output path to indicate the stimuli aggregation
    parser.add_argument('--output_path', default='hcp1200_rest_removed_z_scored_hrf_5_parcellated',type=str,help='Where to put the output data')
    args = parser.parse_args()

    output_path = os.path.join(args.output_path,'age')
    os.makedirs(output_path,exist_ok=True)
    base_dir = os.getenv("HCP_PROCESSING_DIR")

    subject_data = pd.read_csv(os.path.join(base_dir,args.subject_data_csv))
    mean_age = subject_data['Age_in_Yrs'].mean()
    std_age = subject_data['Age_in_Yrs'].std()

    for index, row in subject_data.iterrows():
        subject_id = row['study_subject_id']
        age = row['Age_in_Yrs']
        standard_age = (age-mean_age)/std_age
        
        np.save(os.path.join(output_path,f"{subject_id}_age.npy"),np.array([age]))


if __name__=='__main__':
    main()
