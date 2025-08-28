import os
import nibabel as nib
from argparse import ArgumentParser
import numpy as np
from dotenv import load_dotenv
from multiprocessing import Pool
#replacements = {
#        "ses-002_task-s01e06": "ses-002_task-s01e01",
#        "ses-003_task-s01e06": "ses-003_task-s01e01",
#        "ses-004_task-s01e06": "ses-004_task-s01e01"
#    }


parcellation = None
parcellation_path = None
parcellation_name = None
unparcellated_data_path = None
output_path = None
processing_dir = None

def run_subject_parcellate(sub_id):
    #load_dotenv()
    #parser = ArgumentParser(description="parcellating data based on inputbrain parcellation")
    #parser.add_argument("--parcellation", help="parcellation", type=str)
    #parser.add_argument("--parcellation_path", help="path to parcellation if not default", type=str)
    #parser.add_argument("--parcellation_name", help="Names the parcellation if using custom path",type=str)
    #parser.add_argument("--unparcellated_data_path", help="path of data to parcellate", type=str, default='./hcp1200_non_7t_localizers')
    #parser.add_argument("--output_path", help="path to output parcellated data", type=str, default='./hcp1200_non_7t_localizers_parcellated')
    #args = parser.parse_args()

    #data_path = os.path.join('anon_7t_filtered_no_qc_issue_global_z')
    #new_output_path = os.path.join('anon_7t_filtered_no_qc_issue_global_z_parcellated')

    #processing_dir = os.getenv('HCP_PROCESSING_DIR')
    data_path = unparcellated_data_path if os.path.isabs(unparcellated_data_path) else os.path.join(processing_dir,unparcellated_data_path)
    new_output_path = output_path if os.path.isabs(output_path) else os.path.join(processing_dir,output_path)
    os.makedirs(new_output_path, exist_ok=True)

    if parcellation == '4s1056':
        atlas_dlabel = '/orcd/data/satra/001/users/jsmentch/atlases/atlas-4S1056Parcels/atlas-4S1056Parcels_space-fsLR_den-91k_dseg.dlabel.nii'
        atlas_parcel_remap = {533: 532, 903:905}
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
    elif parcellation == '4s656':
        atlas_dlabel = '/orcd/data/satra/001/users/jsmentch/atlases/atlas-4S656Parcels/atlas-4S656Parcels_space-fsLR_den-91k_dseg.dlabel.nii'
        atlas_parcel_remap = {}#{533: 532, 903:905}
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
    elif parcellation == '4s156':
        atlas_dlabel = '/orcd/data/satra/001/users/jsmentch/atlases/atlas-4S156Parcels/atlas-4S156Parcels_space-fsLR_den-91k_dseg.dlabel.nii'
        atlas_parcel_remap = {}#{533: 532, 903:905}
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
    elif parcellation == '4s256':
        atlas_dlabel = '/orcd/data/satra/001/users/jsmentch/atlases/atlas-4S256Parcels/atlas-4S256Parcels_space-fsLR_den-91k_dseg.dlabel.nii'
        atlas_parcel_remap = {}#{533: 532, 903:905}
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
    elif parcellation == '4s356':
        atlas_dlabel = '/orcd/data/satra/001/users/jsmentch/atlases/atlas-4S356Parcels/atlas-4S356Parcels_space-fsLR_den-91k_dseg.dlabel.nii'
        atlas_parcel_remap = {}#{533: 532, 903:905}
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
    elif parcellation == '4s556':
        atlas_dlabel = '/orcd/data/satra/001/users/jsmentch/atlases/atlas-4S556Parcels/atlas-4S556Parcels_space-fsLR_den-91k_dseg.dlabel.nii'
        atlas_parcel_remap = {}#{533: 532, 903:905}
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
    elif parcellation == '4s756':
        atlas_dlabel = '/orcd/data/satra/001/users/jsmentch/atlases/atlas-4S756Parcels/atlas-4S756Parcels_space-fsLR_den-91k_dseg.dlabel.nii'
        atlas_parcel_remap = {}#{533: 532, 903:905}
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
    elif parcellation == '4s856':
        atlas_dlabel = '/orcd/data/satra/001/users/jsmentch/atlases/atlas-4S856Parcels/atlas-4S856Parcels_space-fsLR_den-91k_dseg.dlabel.nii'
        atlas_parcel_remap = {}#{533: 532, 903:905}
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
    elif parcellation == '4s956':
        atlas_dlabel = '/orcd/data/satra/001/users/jsmentch/atlases/atlas-4S956Parcels/atlas-4S956Parcels_space-fsLR_den-91k_dseg.dlabel.nii'
        atlas_parcel_remap = {}#{533: 532, 903:905}
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
    elif parcellation=='tian':
        atlas_dlabel = '/home/wilke18/Schaefer2018_400Parcels_17Networks_order_Tian_Subcortex_S4.dlabel.nii'
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
        atlas_parcel_remap = {}#{533:532, 903:905}
    elif parcellation=='glasser':
        atlas_dlabel='/orcd/data/satra/001/users/jsmentch/atlases/atlas-Glasser/atlas-Glasser_space-fsLR_den-91k_dseg.dlabel.nii'
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
        atlas_parcel_remap = {}
    elif parcellation=='4s456':
        atlas_dlabel = '/orcd/data/satra/001/users/jsmentch/atlases/atlas-4S456Parcels/atlas-4S456Parcels_space-fsLR_den-91k_dseg.dlabel.nii'
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
        atlas_parcel_remap = {}#{533:532, 903:905}
    elif parcellation_path and parcellation_name:
        atlas_dlabel = parcellation_path if os.path.isabs(parcellation_path) else os.path.join(processing_dir,parcellation_path)
        img = nib.load(atlas_dlabel)
        atlas_data=img.get_fdata()
        atlas_data=atlas_data[0,:]
        atlas_parcel_remap = {}
    else:
        raise ValueError(f"Parcellation {parcellation} or no parcellation path+name specified not supported")

    parcellation_name = parcellation if parcellation else parcellation_name
    voxels_for_parcel = {i+1: np.where(atlas_data==int(i+1))[0] for i in range(int(max(atlas_data)))}

    hcp_folders_to_parcellate = ['movie_responses','localizer_responses']
    
    
    subject_path = os.path.join(data_path,'localizer_responses')
    subjects = os.listdir(subject_path)
    return_val = 0

    
    #Localizer responses
    task_path = os.path.join(data_path,'localizer_responses',sub_id)
    tasks = os.listdir(task_path)
    for task in tasks:
            contrasts = os.listdir(os.path.join(task_path,task))
            for contrast in contrasts:
                return_val += 1
                file_path = os.path.join(task_path,task, contrast)
                contrast_output_path = os.path.join(new_output_path,parcellation_name,'localizer_responses',sub_id,task)
                os.makedirs(contrast_output_path,exist_ok=True)
            
                data = np.load(file_path)#nib.load(data_path).get_fdata()
                t_stats = data['t_stats']
                z_stats = data['z_stats']

                output_file_name = os.path.splitext(contrast)[0]
            
                mean_t_stats = parcellate_data(t_stats,voxels_for_parcel,atlas_parcel_remap,method='mean')
                median_t_stats = parcellate_data(t_stats,voxels_for_parcel,atlas_parcel_remap,method='median')

                mean_z_stats = parcellate_data(z_stats,voxels_for_parcel,atlas_parcel_remap,method='mean')
                median_z_stats = parcellate_data(z_stats,voxels_for_parcel,atlas_parcel_remap,method='median')
            
                np.save(os.path.join(contrast_output_path,f"{output_file_name}_mean_t_stats.npy"),mean_t_stats)
                np.save(os.path.join(contrast_output_path,f"{output_file_name}_median_t_stats.npy"),median_t_stats)
                np.save(os.path.join(contrast_output_path,f"{output_file_name}_mean_z_stats.npy"),mean_z_stats)
                np.save(os.path.join(contrast_output_path,f"{output_file_name}_median_z_stats.npy"),median_z_stats)
    return return_val


def parcellate_data(data,  voxels_for_parcel, atlas_parcel_remap={}, method='mean'):
    if method == 'mean':
        func = np.average
    elif method == 'median':
        func = np.median
    else:
        raise ValueError(f"Method {method} not supported")

    if len(data.shape)==1:
        new_data = np.zeros((int(max(voxels_for_parcel.keys()))))
    else:
        new_data = np.zeros((data.shape[0],int(max(voxels_for_parcel.keys()))))

    for i in range(int(max(voxels_for_parcel.keys()))):
        if len(data.shape)==1:
            if (i+1) in atlas_parcel_remap:
                new_data[i] = func(data[voxels_for_parcel[atlas_parcel_remap[i+1]]])
            else:
                new_data[i] = func(data[voxels_for_parcel[i+1]])
        else:
            if (i+1) in atlas_parcel_remap:
                new_data[:,i] = func(data[:,voxels_for_parcel[atlas_parcel_remap[i+1]]],axis=1)
            else:
                new_data[:,i] = func(data[:,voxels_for_parcel[i+1]],axis=1)
    return new_data



def main():

    load_dotenv()
    parser = ArgumentParser(description="parcellating data based on inputbrain parcellation")
    parser.add_argument("--parcellation", help="parcellation", type=str)
    parser.add_argument("--parcellation_path", help="path to parcellation if not default", type=str)
    parser.add_argument("--parcellation_name", help="Names the parcellation if using custom path",type=str)
    parser.add_argument("--unparcellated_data_path", help="path of data to parcellate", type=str, default='./hcp1200_non_7t_localizers')
    parser.add_argument("--output_path", help="path to output parcellated data", type=str, default='./hcp1200_non_7t_localizers_parcellated')
    args = parser.parse_args()

    #data_path = os.path.join('anon_7t_filtered_no_qc_issue_global_z')
    #new_output_path = os.path.join('anon_7t_filtered_no_qc_issue_global_z_parcellated')

    global parcellation, parcellation_path, parcellation_name, unparcellated_data_path, output_path, processing_dir
    parcellation = args.parcellation
    parcellation_path = args.parcellation_path
    parcellation_name = args.parcellation_name
    unparcellated_data_path = args.unparcellated_data_path
    output_path = args.output_path

    processing_dir = os.getenv('HCP_PROCESSING_DIR')
    data_path = unparcellated_data_path if os.path.isabs(unparcellated_data_path) else os.path.join(processing_dir,unparcellated_data_path)
    new_output_path = output_path if os.path.isabs(output_path) else os.path.join(processing_dir,output_path)
    os.makedirs(new_output_path, exist_ok=True)

    data_path = unparcellated_data_path if os.path.isabs(unparcellated_data_path) else os.path.join(processing_dir,unparcellated_data_path)
    subject_path = os.path.join(data_path,'localizer_responses')
    subjects = os.listdir(subject_path)

    with Pool(processes=32) as pool:
        results = pool.map(run_subject_parcellate, subjects)
    print(results)



if __name__=='__main__':
    main()
