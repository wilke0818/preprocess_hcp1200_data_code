import os
import argparse
from dotenv import load_dotenv
import pandas as pd

import math

def main():
    load_dotenv()

    # example call: python make_non_localizer_datasheets.py --parcellation 4s1056 --data_column gender
    parser = argparse.ArgumentParser(description="A simple script for ...")
    parser.add_argument('--subject_data_csv', default='filtered_restricted_subject_data.csv', type=str, help='Path to subject data CSV')
    parser.add_argument('--stimuli_data_v1', default='Pre_20140821_version',type=str,help='Path to stimuli data based on version')
    parser.add_argument('--stimuli_data_v2', default='Post_20140821_version',type=str,help='Path to stimuli data based on version')
    parser.add_argument('--input_parcellation', default='4s1056',type=str,help='Parcellation used')
    parser.add_argument('--parcellated_data_dir', default='hcp1200_rest_removed_z_scored_hrf_5_parcellated')
    parser.add_argument('--data_column', default='gender')
    
    #assumes these two are the same, if not use output path to indicate the stimuli aggregation
    parser.add_argument('--input_aggregation_method',type=str,help='Aggregation method of parcels for stimuli')

    parser.add_argument('--output_path', default='non_localizer_datasheets',type=str,help='Where to put the output data')
    args = parser.parse_args()

    data_dir = os.path.join(args.parcellated_data_dir,args.input_parcellation)#os.path.join(os.getenv("HCP_PARCELLATED_DATA_DIR"),args.parcellation)
    base_dir = os.getenv("HCP_PROCESSING_DIR")

    subject_data = pd.read_csv(os.path.join(base_dir,args.subject_data_csv))
    subject_data = subject_data[['study_subject_id','7T_fMRI_Mov_Vrs','family_grouping','Age_in_Yrs','Gender','Ethnicity','Race']]

    contrast_datasheets = []
    non_family_count = 1

    for index, row in subject_data.iterrows():
        subject = row['study_subject_id']
        stimuli_path = args.stimuli_data_v1 if row['7T_fMRI_Mov_Vrs']==1 else args.stimuli_data_v2
        if row['family_grouping'] and not pd.isna(row['family_grouping']):
            print(row['family_grouping'])
            group_id = row['family_grouping']
        else:
            group_id = f"NOFAM-{non_family_count}"
            non_family_count += 1

        age = row['Age_in_Yrs']
        gender = row['Gender']
        ethnicity = row['Ethnicity']
        race = row['Race']
        #subject_localizer_path = os.path.join(data_dir,'localizer_responses',subject)
        subject_output_path = os.path.join(args.parcellated_data_dir,args.data_column,f"{subject}_{args.data_column}.npy")
        subject_movie_path = os.path.join(data_dir,'naturalistic_stimuli_responses',subject)
        movies = [movie for movie in os.listdir(subject_movie_path) if args.input_aggregation_method is None or args.input_aggregation_method in movie]
        #movies = [movie for movie in os.listdir(subject_movie_path) if args.stimuli_aggregation_method in movie]
        for movie in movies:
                    movie_name = '_'.join(os.path.splitext(movie)[0].split('_')[:-1]) if args.input_aggregation_method else os.path.splitext(movie)[0]#remove mean/median tag
                    stimuli_name = f"{movie_name}" if row['7T_fMRI_Mov_Vrs']==1 else f"{movie_name}_v2"
                    #sanity check
                    #assert os.path.exists(os.path.join(task_path,contrast_path))
                    assert os.path.exists(os.path.join(subject_movie_path,movie))
                    assert os.path.exists(os.path.join(base_dir,stimuli_path,f"{stimuli_name}.mp4"))
                    contrast_datasheets.append({
                        'subject': subject,
                        'group_id': group_id,
                        'stimuli_path': os.path.abspath(os.path.join(base_dir,stimuli_path,f"{stimuli_name}.mp4")),
                        'subject_stimuli_response_path': os.path.abspath(os.path.join(subject_movie_path,movie)),
                        'localizer_path': os.path.abspath(subject_output_path),
                        'age': age,
                        'gender': gender,
                        'race': race,
                        'ethnicity': ethnicity
                    })
    
    output_dir = os.path.join(base_dir,args.output_path,args.input_parcellation)
    os.makedirs(output_dir,exist_ok=True)
    df = pd.DataFrame(contrast_datasheets)
    df.to_csv(os.path.join(output_dir,f"{args.data_column}.csv"),index=False)

if __name__=='__main__':
    main()
