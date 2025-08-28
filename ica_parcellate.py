import numpy as np
import nibabel as nib
from nibabel import cifti2
import os
from pathlib import Path
from argparse import ArgumentParser
from dotenv import load_dotenv

def apply_group_ica_to_cifti(subject_cifti_path, melodic_ic_path, output_path=None):
    """
    Apply group ICA spatial maps to individual subject CIFTI files to extract component timecourses.
    
    Parameters:
    -----------
    subject_cifti_path : str
        Path to subject's CIFTI file (91282 × Y timepoints)
    melodic_ic_path : str
        Path to melodic_IC.dscalar.nii (X components × 91282)
    output_path : str, optional
        Path for output file. If None, creates one based on input filename
    
    Returns:
    --------
    component_timecourses : np.ndarray
        Array of shape (X components × Y timepoints)
    """
    
    # Load the ICA spatial maps
    print(f"Loading ICA spatial maps from {melodic_ic_path}")
    ica_img = nib.load(melodic_ic_path)
    ica_data = ica_img.get_fdata()  # Shape: (X components, 91282)
    n_components = ica_data.shape[0]
    
    # Load the subject's CIFTI file
    print(f"Loading subject data from {subject_cifti_path}")
    subj_data = np.load(subject_cifti_path).T
    #subj_data = subj_img.get_fdata()  # Shape: (91282, Y timepoints)
    n_timepoints = subj_data.shape[1]
    
    print(f"Subject data shape: {subj_data.shape}")
    print(f"ICA maps shape: {ica_data.shape}")
    print(f"Computing {n_components} component timecourses for {n_timepoints} timepoints")
    
    # Compute component timecourses
    # For each component, multiply its spatial map by the subject data
    # This is essentially a weighted average across grayordinates
    component_timecourses = np.zeros((n_components, n_timepoints))
    
    for comp in range(n_components):
        # Get spatial map for this component
        spatial_map = ica_data[comp, :]
        
        # Normalize spatial map (optional but recommended)
        # This ensures components are on similar scales
        spatial_map_norm = spatial_map / np.sqrt(np.sum(spatial_map**2))
        
        # Compute weighted average (dot product)
        component_timecourses[comp, :] = np.dot(spatial_map_norm, subj_data)
    
    mean_per_component = np.mean(component_timecourses, axis=1, keepdims=True)
    std_per_component = np.std(component_timecourses, axis=1, keepdims=True)

    # Apply z-score normalization
    epsilon = 1e-8
    final_normalized_timecourses = (component_timecourses - mean_per_component) / (std_per_component + epsilon)

    # Save output if path provided
    if output_path:
        if os.path.splitext(output_path)[1]=='.npy':
            np.save(output_path,final_normalized_timecourses.T)
        else:
            save_component_timecourses(final_normalized_timecourses, subj_img, output_path)
    
    return final_normalized_timecourses


def save_component_timecourses(timecourses, original_cifti, output_path):
    """
    Save component timecourses as a new CIFTI file.
    
    Parameters:
    -----------
    timecourses : np.ndarray
        Component timecourses (n_components × n_timepoints)
    original_cifti : nibabel cifti image
        Original subject CIFTI to copy header information from
    output_path : str
        Path to save output file
    """
    
    # Create a new CIFTI axis for components
    n_components = timecourses.shape[0]
    component_axis = cifti2.ScalarAxis(['component_%d' % i for i in range(n_components)])
    
    # Get the time axis from the original file
    time_axis = original_cifti.header.get_axis(1)
    
    # Create new CIFTI header
    new_header = cifti2.Cifti2Header.from_axes((component_axis, time_axis))
    
    # Create and save new CIFTI image
    new_img = cifti2.Cifti2Image(timecourses, new_header)
    nib.save(new_img, output_path)
    print(f"Saved component timecourses to {output_path}")


def process_multiple_subjects(subject_cifti_dir, melodic_ic_path, output_dir, 
                            subject_pattern="*.dtseries.nii"):
    """
    Process multiple subjects in batch.
    
    Parameters:
    -----------
    subject_cifti_dir : str
        Directory containing subject CIFTI files
    melodic_ic_path : str
        Path to melodic_IC.dscalar.nii
    output_dir : str
        Directory to save output files
    subject_pattern : str
        Pattern to match subject files (default: "*.dtseries.nii")
    """
    
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Find all subject files
    subject_files = list(Path(subject_cifti_dir).glob(subject_pattern))
    print(f"Found {len(subject_files)} subject files")
    
    # Process each subject
    for subj_file in subject_files:
        print(f"\nProcessing {subj_file.name}")
        
        # Create output filename
        output_name = subj_file.stem + "_ica_timecourses.dtseries.nii"
        output_path = os.path.join(output_dir, output_name)
        
        try:
            # Apply ICA
            timecourses = apply_group_ica_to_cifti(
                str(subj_file), 
                melodic_ic_path, 
                output_path
            )
            
            print(f"Successfully processed {subj_file.name}")
            print(f"Output shape: {timecourses.shape}")
            
        except Exception as e:
            print(f"Error processing {subj_file.name}: {str(e)}")
            continue


def validate_ica_application(subject_cifti_path, melodic_ic_path, component_timecourses):
    """
    Validate the ICA application by checking variance explained.
    
    Parameters:
    -----------
    subject_cifti_path : str
        Path to original subject CIFTI
    melodic_ic_path : str
        Path to ICA spatial maps
    component_timecourses : np.ndarray
        Computed component timecourses
    """
    
    # Load data
    subj_data = np.load(subject_cifti_path)
    #subj_data = subj_img.get_fdata()
    
    ica_img = nib.load(melodic_ic_path)
    ica_data = ica_img.get_fdata()
    
    # Reconstruct data from components
    reconstructed = np.dot(ica_data.T, component_timecourses)
    
    # Calculate variance explained
    orig_var = np.var(subj_data)
    residual_var = np.var(subj_data - reconstructed)
    var_explained = 1 - (residual_var / orig_var)
    
    print(f"\nValidation Results:")
    print(f"Original data variance: {orig_var:.4f}")
    print(f"Residual variance: {residual_var:.4f}")
    print(f"Variance explained by ICA: {var_explained*100:.2f}%")
    
    return var_explained


# Example usage
if __name__ == "__main__":
    # Single subject example
    load_dotenv()
    parser = ArgumentParser(description="parcellating data based on inputbrain parcellation")
    parser.add_argument("sub_id", help="Subject ID", type=str)
    parser.add_argument("--unparcellated_data_path", help="path of data to parcellate", type=str, default='./hcp1200_filtered_extracted_rest_removed_z_scored_hrf_5')
    parser.add_argument("--output_path", help="path to output parcellated data", type=str, default='./hcp1200_rest_removed_z_scored_hrf_5_parcellated')
    parser.add_argument("--ica_num_components",help="Number of ICA components, will use a default path to get to the melodic file", type=int,default='100')
    args = parser.parse_args()

    #data_path = os.path.join('anon_7t_filtered_no_qc_issue_global_z')
    #new_output_path = os.path.join('anon_7t_filtered_no_qc_issue_global_z_parcellated')

    processing_dir = os.getenv('HCP_PROCESSING_DIR')
    data_path = args.unparcellated_data_path if os.path.isabs(args.unparcellated_data_path) else os.path.join(processing_dir,args.unparcellated_data_path)
    new_output_path = args.output_path if os.path.isabs(args.output_path) else os.path.join(processing_dir,args.output_path)
    os.makedirs(new_output_path, exist_ok=True)

    melodic_ic = os.path.join(processing_dir,f"HCP_PTN1200_recon2/groupICA/groupICA_3T_HCP1200_MSMAll_d{args.ica_num_components}.ica/melodic_IC.dscalar.nii")

    num_components = args.ica_num_components

    #get ICA
    #get parcellation choice
    #create separate ICA datasheets?
    movie_path = os.path.join(data_path,'naturalistic_stimuli_responses',args.sub_id)
    movie_files = os.listdir(movie_path)

    for movie_file in movie_files:
        subject_cifti = os.path.join(movie_path, movie_file)
        output_path = os.path.join(new_output_path,f"ica_{num_components}",'naturalistic_stimuli_responses',args.sub_id)
        os.makedirs(output_path,exist_ok=True)

        movie_output_name = os.path.splitext(movie_file)[0]
        output_file = os.path.join(output_path,f"{movie_output_name}.npy")

        # Apply ICA
        timecourses = apply_group_ica_to_cifti(subject_cifti, melodic_ic, output_file)


        # Validate results
        #validate_ica_application(subject_cifti, melodic_ic, timecourses)

    task_path = os.path.join(data_path,'localizer_responses',args.sub_id)
    task_path = os.path.join(data_path,'localizer_responses',args.sub_id)
    tasks = os.listdir(task_path)
    for task in tasks:
        contrasts = os.listdir(os.path.join(task_path,task))
        for contrast in contrasts:
            file_path = os.path.join(task_path,task, contrast)

            data = np.load(file_path)#nib.load(data_path).get_fdata()
            t_stats = data['t_stats']
            z_stats = data['z_stats']

            output_file_name = os.path.splitext(contrast)[0]

            subject_cifti = os.path.join(movie_path, movie_file)
            output_path = os.path.join(new_output_path,f"ica_{num_components}",'localizer_responses',args.sub_id,task)
            os.makedirs(output_path,exist_ok=True)

            print(f"Loading ICA spatial maps from {melodic_ic}")
            ica_img = nib.load(melodic_ic)
            ica_data = ica_img.get_fdata()  # Shape: (X components, 91282)
            n_components = ica_data.shape[0]

            component_timecourses_t_stats = np.zeros((n_components,))
            component_timecourses_z_stats = np.zeros((n_components,))

            for comp in range(n_components):
                # Get spatial map for this component
                spatial_map = ica_data[comp, :]

                # Normalize spatial map (optional but recommended)
                # This ensures components are on similar scales
                spatial_map_norm = spatial_map / np.sqrt(np.sum(spatial_map**2))

                # Compute weighted average (dot product)
                component_timecourses_t_stats[comp] = np.dot(spatial_map_norm, t_stats)
                component_timecourses_z_stats[comp] = np.dot(spatial_map_norm, z_stats)

            
            # Apply ICA
            np.save(os.path.join(output_path,f"{output_file_name}_t_stats.npy"),component_timecourses_t_stats)
            np.save(os.path.join(output_path,f"{output_file_name}_z_stats.npy"),component_timecourses_z_stats)

    # Batch processing example
    # process_multiple_subjects(
    #     subject_cifti_dir="/path/to/subjects",
    #     melodic_ic_path="/path/to/melodic_IC.dscalar.nii",
    #     output_dir="/path/to/output"
    # )
