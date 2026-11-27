import sys
from datetime import datetime
from pathlib import Path
import logging
import numpy as np
from typing import List, Optional, Union
import scipy.signal as signal
import pandas as pd

from skellymodels.managers.animal import Animal
from skellymodels.models.tracking_model_info import ModelInfo, MediapipeModelInfo

try:
    from dlc_reconstruction.reconstruction_to_3d.reconstruction import reconstruct_3d
    from dlc_reconstruction.reconstruction_to_3d.visualization import plot_3d_scatter
    from dlc_reconstruction.reconstruction_to_3d.postprocessing import process_and_filter_data
    from dlc_reconstruction.reconstruction_to_3d.compile_dlc_csv_to_2d_data import compile_dlc_csvs
except ImportError:
    base_package_path = Path(__file__).parent.parent
    print(f"adding base_package_path: {base_package_path} : to sys.path")
    sys.path.insert(0, str(base_package_path))  # add parent directory to sys.path
    from dlc_reconstruction.reconstruction_to_3d.reconstruction import reconstruct_3d
    from dlc_reconstruction.reconstruction_to_3d.visualization import plot_3d_scatter
    from dlc_reconstruction.reconstruction_to_3d.postprocessing import process_and_filter_data
    from dlc_reconstruction.reconstruction_to_3d.compile_dlc_csv_to_2d_data import compile_dlc_csvs


# Configure logger
logger = logging.getLogger(__name__)

def butter_lowpass_filter(data, cutoff, sampling_rate, order):
    """ Run a low pass butterworth filter on a single column of data"""
    nyquist_freq = 0.5*sampling_rate
    normal_cutoff = cutoff / nyquist_freq
    # Get the filter coefficients 
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
    y = signal.filtfilt(b, a, data)
    return y

def butterworth_filter_2d_data(cams_frames_markers_xy: np.ndarray) -> np.ndarray:
    print("Applying butterworth filter to 2d data")
    output_array = np.zeros_like(cams_frames_markers_xy)
    for camera in range(cams_frames_markers_xy.shape[0]):
        for marker in range(cams_frames_markers_xy.shape[2]):
            for dim in range(cams_frames_markers_xy.shape[3]):
                output_array[camera, :, marker, dim] = butter_lowpass_filter(
                    cams_frames_markers_xy[camera, :, marker, dim],
                    cutoff=4,
                    sampling_rate=90,
                    order=4
                )
    return output_array

def interpolate_2d_data(cam_frame_marker_xy: np.ndarray, method_to_use = 'linear', order = 3) -> np.ndarray:
    """ Takes in a 3d skeleton numpy array from freemocap and interpolates missing NaN values"""
    print(f"number of NaNs to be interpolated: {np.count_nonzero(np.isnan(cam_frame_marker_xy))} out of {np.count_nonzero(cam_frame_marker_xy)} points")
    interpolated_data = np.zeros_like(cam_frame_marker_xy)
    for cam in range(cam_frame_marker_xy.shape[0]):
        skeleton_data=cam_frame_marker_xy[cam, :, :, :]
        num_frames = skeleton_data.shape[0]
        num_markers = skeleton_data.shape[1]

        for marker in range(num_markers):
            this_marker_skel3d_data = skeleton_data[:,marker,:]
            df = pd.DataFrame(this_marker_skel3d_data)
            df2 = df.interpolate(method = method_to_use,axis = 0, order = order) #use pandas interpolation methods to fill in missing data
            # df.interpolate(method=method_to_use, order = 5)
            this_marker_interpolated_skel3d_array = np.array(df2)
            #replace the remaining NaN values (the ones that often happen at the start of the recording)
            this_marker_interpolated_skel3d_array = np.where(np.isfinite(this_marker_interpolated_skel3d_array), this_marker_interpolated_skel3d_array, np.nanmean(this_marker_interpolated_skel3d_array))
            
            interpolated_data[cam,:,marker,:] = this_marker_interpolated_skel3d_array

    return interpolated_data


def process_recording_session(
    path_to_recording_folder: Union[str, Path],
    path_to_dlc_yaml: str|Path,
    path_to_calibration_toml: Optional[Path] = None,
    path_to_folder_of_dlc_csvs: Optional[Path] = None,
    use_skellyforge: bool = True,
    filter_order: int = 4,
    cutoff_frequency: float = 6.0,
    sampling_rate: float = 90.0,
    dlc_confidence_threshold: float = 0.6,
    landmark_names: Optional[List[str]] = None,
    create_visualization: bool = True,
    prefix: str = "head"
) -> np.ndarray:
    """
    Process a recording session from 2D DLC data to 3D reconstruction with optional filtering.
    
    Args:
        path_to_recording_folder: Path to the recording folder
        path_to_calibration_toml: Path to the calibration TOML file (if None, will search in recording folder)
        path_to_folder_of_dlc_csvs: Path to the folder containing DLC CSV files (if None, will use 'dlc_data' subfolder)
        use_skellyforge: Whether to use SkellyForge for filtering the data
        filter_order: Order of the Butterworth filter
        cutoff_frequency: Cutoff frequency for the Butterworth filter
        sampling_rate: Sampling rate of the data in Hz
        confidence_threshold: Confidence threshold for DLC data
        landmark_names: Names of the landmarks (if None, will use default landmarks)
        create_visualization: Whether to create a 3D visualization
        
    Returns:
        Processed 3D data array
    """

    # Convert path to Path object if it's a string
    path_to_recording_folder = Path(path_to_recording_folder)
    
    # Set default paths if not provided
    if path_to_calibration_toml is None:
        path_to_calibration_toml = list(path_to_recording_folder.glob('*calibration.toml'))[0]
    
    # Set default landmark names if not provided
    # if landmark_names is None:
    #     landmark_names = [
    #         'right_knee',
    #         'right_ankle',
    #         'right_foot_index',
    #         'right_heel',
    #     ]

    # Output directory setup
    path_to_output_folder = path_to_recording_folder / 'output_data'
    path_to_output_folder.mkdir(parents=True, exist_ok=True)

    path_to_raw_data_folder = path_to_output_folder / 'raw_data'
    path_to_raw_data_folder.mkdir(parents=True, exist_ok=True)  

    if path_to_folder_of_dlc_csvs is None:
        path_to_folder_of_dlc_csvs = path_to_output_folder / 'dlc'

    # Load and process 2D data
    logger.info("Compiling DLC CSV files")
    dlc_2d_array = compile_dlc_csvs(
        path_to_folder_of_dlc_csvs,
        confidence_threshold=dlc_confidence_threshold
    )

    print(f"shape of 2d array: {dlc_2d_array.shape}")

    # dlc_2d_array = interpolate_2d_data(dlc_2d_array)

    # dlc_2d_array = butterworth_filter_2d_data(dlc_2d_array)
    
    # Reconstruct 3D data
    logger.info("Reconstructing 3D data")
    dlc_3d_array = reconstruct_3d(dlc_2d_array, path_to_calibration_toml)
    
    # Save raw 3D data
    logger.info("Saving raw 3D data")
    np.save(
        path_to_raw_data_folder / 'dlc_3dData_numFrames_numTrackedPoints_spatialXYZ.npy', 
        dlc_3d_array
    )

    # Apply filtering if requested
    if use_skellyforge:
        logger.info("Applying SkellyForge filters to 3D data")
        dlc_3d_array = process_and_filter_data(
            dlc_3d_array,
            landmark_names,
            cutoff_frequency,
            sampling_rate,
            filter_order
        )

    logger.info("Processing with skeleton model")
    model_info:ModelInfo = ModelInfo.from_config_path(Path(path_to_dlc_yaml))
    
    skeleton = Animal.from_tracked_points_numpy_array(
        name = model_info.name,
        model_info= model_info,
        tracked_points_numpy_array=dlc_3d_array
    )

    skeleton.calculate()

    path_to_save_dlc_data = path_to_output_folder / "dlc"
    path_to_save_dlc_data.mkdir(parents=True, exist_ok=True)

    skeleton.save_out_numpy_data(path_to_save_dlc_data, prefix=prefix)
    skeleton.save_out_csv_data(path_to_save_dlc_data, prefix=prefix)
    skeleton.save_out_all_data_csv(path_to_save_dlc_data, prefix=prefix)
    skeleton.save_out_all_data_parquet(path_to_save_dlc_data, prefix=prefix)


    if create_visualization:
        logger.info("Creating 3D visualization")
        data_dict = {'dlc_data': dlc_3d_array}
        plot_3d_scatter(data_dict)

    with open(path_to_save_dlc_data / f"{prefix}_metadata.txt", "w") as f:
        f.write(f"Processing time: {datetime.now()}\n")
        f.write(f"Input data: {path_to_folder_of_dlc_csvs}\n")
        f.write(f"Calibration toml: {path_to_calibration_toml}\n")
        f.write(f"Reconstruction yaml: {path_to_dlc_yaml}\n")
        f.write("Processing parameters:\n")
        f.write(f"\tUse Skellyforge: {use_skellyforge}\n")
        f.write(f"\tFilter order: {filter_order}\n")
        f.write(f"\tCutoff frequency: {cutoff_frequency}\n")
        f.write(f"\tSample rate: {sampling_rate}\n")
        f.write(f"\tConfidence threshold: {dlc_confidence_threshold}\n")
    
    return dlc_3d_array


LAB_REPO_PATH = Path("/home/scholl-lab/Documents/git_repos/dlc_to_3d")
LAB_PLAYGROUND_PATH = Path("/home/scholl-lab/Documents/git_repos/freemocap_playground")


def build_argument_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="Triangulate DLC 2D output to 3D and filter it with SkellyForge."
    )
    parser.add_argument(
        "recording_folder",
        nargs="?",
        type=Path,
        default=Path("/home/scholl-lab/ferret_recordings/session_2025-07-11_ferret_757_EyeCamera_P43_E15__1/clips/0m_37s-1m_37s"),
        help="Recording folder (the one containing mocap_data/)",
    )
    parser.add_argument(
        "calibration_toml",
        nargs="?",
        type=Path,
        default=Path("/home/scholl-lab/ferret_recordings/session_2025-07-09_ferret_757_EyeCameras_P41_E13/calibration/session_2025-07-09_ferret_757_EyeCameras_P41_E13_camera_calibration.toml"),
        help="Calibration toml",
    )

    # Which models to run
    parser.add_argument("--skip-toy", "-t", action="store_true", help="Don't triangulate the toy model")
    parser.add_argument("--validation", "-v", action="store_true", help="Only triangulate the validation (head-only) model")

    # Filtering, shared by all models
    parser.add_argument("--no-skellyforge", dest="use_skellyforge", action="store_false", help="Skip SkellyForge filtering")
    parser.add_argument("--filter-order", type=int, default=4, help="Butterworth order (applied with filtfilt)")
    parser.add_argument("--cutoff-frequency", type=float, default=15.0, help="Butterworth cutoff in Hz")
    parser.add_argument("--sampling-rate", type=float, default=90.0, help="Mocap frame rate in Hz")
    parser.add_argument("--create-visualization", action="store_true", help="Show a 3D scatter plot of the output")

    # Per-model inputs; DLC folders are relative to <recording_folder>/mocap_data/dlc_output
    parser.add_argument("--head-yaml", type=Path, default=LAB_REPO_PATH / "dlc_reconstruction/ferret_head_and_spine.yaml")
    parser.add_argument("--head-dlc-folder", default="head_body_eyecam_retrain_test_v2")
    parser.add_argument("--head-confidence-threshold", type=float, default=0.4)
    parser.add_argument("--toy-yaml", type=Path, default=LAB_PLAYGROUND_PATH / "dlc_reconstruction/toy.yaml")
    parser.add_argument("--toy-dlc-folder", default="toy_model_v2")
    parser.add_argument("--toy-confidence-threshold", type=float, default=0.0)
    parser.add_argument("--validation-yaml", type=Path, default=LAB_REPO_PATH / "dlc_reconstruction/ferret_head_only.yaml")
    parser.add_argument("--validation-dlc-folder", default="error_measurement_model")
    parser.add_argument("--validation-confidence-threshold", type=float, default=0.4)
    return parser


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    args = build_argument_parser().parse_args()

    if not args.recording_folder.exists():
        print(f"Error: Directory does not exist: {args.recording_folder}")
        sys.exit(1)

    mocap_data_folder = args.recording_folder / "mocap_data"
    dlc_output_folder = mocap_data_folder / "dlc_output"
    shared_parameters = dict(
        path_to_recording_folder=mocap_data_folder,
        path_to_calibration_toml=args.calibration_toml,
        use_skellyforge=args.use_skellyforge,
        filter_order=args.filter_order,
        cutoff_frequency=args.cutoff_frequency,
        sampling_rate=args.sampling_rate,
        create_visualization=args.create_visualization,
    )

    if args.validation:
        process_recording_session(
            path_to_dlc_yaml=args.validation_yaml,
            path_to_folder_of_dlc_csvs=dlc_output_folder / args.validation_dlc_folder,
            dlc_confidence_threshold=args.validation_confidence_threshold,
            prefix="head",
            **shared_parameters,
        )
        sys.exit(0)

    process_recording_session(
        path_to_dlc_yaml=args.head_yaml,
        path_to_folder_of_dlc_csvs=dlc_output_folder / args.head_dlc_folder,
        dlc_confidence_threshold=args.head_confidence_threshold,
        prefix="head",
        **shared_parameters,
    )
    if not args.skip_toy:
        process_recording_session(
            path_to_dlc_yaml=args.toy_yaml,
            path_to_folder_of_dlc_csvs=dlc_output_folder / args.toy_dlc_folder,
            dlc_confidence_threshold=args.toy_confidence_threshold,
            prefix="toy",
            **shared_parameters,
        )
