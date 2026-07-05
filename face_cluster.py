import os
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score, v_measure_score
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

class FaceClusteringSystem:
    def __init__(self, eps=0.5, min_samples=2, device=None):
        """
        Initializes the face clustering system.
        
        :param eps: The maximum distance between two samples for one to be considered as in the neighborhood of the other.
        :param min_samples: The number of samples in a neighborhood for a point to be considered as a core point.
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(self.device)
        print(f"Using device: {self.device}")
        
        # 1. Initialize MTCNN for Face Detection
        self.detector = MTCNN(keep_all=False, select_largest=True, device=self.device)
        
        # 2. Initialize FaceNet for Facial Embeddings (Pre-trained on vggface2)
        self.embedder = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        
        # Clustering Hyperparameters
        self.eps = eps
        self.min_samples = min_samples
        
        # Placeholders for data tracking
        self.image_paths = []
        self.embeddings = []

    def extract_embeddings(self, input_dir):
        """
        Iterates through the dataset, detects faces, and generates embeddings.
        """
        input_path = Path(input_dir)
        valid_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
        
        all_files = [p for p in input_path.rglob('*') if p.suffix.lower() in valid_extensions]
        
        if not all_files:
            print(f"No valid images found in {input_dir}")
            return False

        print(f"Processing {len(all_files)} images for face detection and embedding extraction...")
        
        self.image_paths = []
        self.embeddings = []

        for img_path in tqdm(all_files):
            try:
                # Open image
                with Image.open(img_path) as img:
                    img = img.convert('RGB')
                    
                    # Detect face and get cropped face tensor
                    face_tensor = self.detector(img)
                    
                    if face_tensor is not None:
                        # Stack batch dimension and move to device
                        face_tensor = face_tensor.unsqueeze(0).to(self.device)
                        
                        # Generate embedding vector
                        with torch.no_grad():
                            embedding = self.embedder(face_tensor).flatten().cpu().numpy()
                        
                        self.image_paths.append(img_path)
                        self.embeddings.append(embedding)
            except Exception as e:
                print(f"Error processing image {img_path.name}: {e}")
                
        self.embeddings = np.array(self.embeddings)
        print(f"Successfully extracted embeddings for {len(self.embeddings)} / {len(all_files)} images.")
        return len(self.embeddings) > 0

    def cluster_faces(self):
        """
        Performs DBSCAN clustering using Cosine Similarity.
        """
        if len(self.embeddings) == 0:
            raise ValueError("No embeddings found. Run `extract_embeddings` first.")
            
        print("Clustering faces using DBSCAN with Cosine Metric...")
        
        # DBSCAN handles cosine metric via 'cosine'. 
        # Note: Cosine distance is 1 - Cosine Similarity.
        self.clusterer = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric='cosine')
        self.labels = self.clusterer.fit_predict(self.embeddings)
        
        # Calculate approximate confidence scores based on core sample distances
        # For DBSCAN, core samples define the center density. We map distance to pseudo-confidence.
        self.confidences = []
        core_samples_indices = set(self.clusterer.core_sample_indices_)
        
        for idx, label in enumerate(self.labels):
            if label == -1:
                self.confidences.append(0.0)  # Noise/Unclassified
            elif idx in core_samples_indices:
                self.confidences.append(0.95) # High confidence core sample
            else:
                self.confidences.append(0.75) # Border sample
                
        return self.labels

    def organize_output(self, output_dir):
        """
        Creates separate folders for each cluster ID and moves images into them.
        Generates a summary CSV report.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        report_data = []
        
        print(f"Organizing organized clusters into: {output_dir}")
        for img_path, label, confidence in zip(self.image_paths, self.labels, self.confidences):
            # Define folder name: -1 goes to "Unclassified", others go to "Person_X"
            folder_name = "Unclassified" if label == -1 else f"Person_{label}"
            cluster_folder = output_path / folder_name
            cluster_folder.mkdir(exist_ok=True)
            
            # Copy file to destination to preserve original data integrity
            dest_path = cluster_folder / img_path.name
            shutil.copy2(img_path, dest_path)
            
            # Record report details
            report_data.append({
                "Image Name": img_path.name,
                "Original Path": str(img_path),
                "Cluster ID": int(label),
                "Confidence Score": float(confidence)
            })
            
        # Generate CSV Report
        df_report = pd.DataFrame(report_data)
        csv_path = output_path / "clustering_report.csv"
        df_report.to_csv(csv_path, index=False)
        print(f"CSV Report generated at: {csv_path}")
        
        return df_report

    def evaluate_performance(self, df_report, ground_truth_dict=None):
        """
        Prints descriptive clustering stats and computes accuracy metrics if ground truth is available.
        
        :param ground_truth_dict: Dictionary mapping image names (str) to true identity labels (str/int)
        """
        print("\n=== CLUSTERING STATISTICS ===")
        total_images = len(df_report)
        unique_clusters = len([c for c in set(self.labels) if c != -1])
        noise_count = np.sum(self.labels == -1)
        
        print(f"Total Images Clustered: {total_images}")
        print(f"Identified Unique Individuals: {unique_clusters}")
        print(f"Unclassified Images (Noise): {noise_count} ({ (noise_count/total_images)*100:.2f}%)")
        
        if len(set(self.labels)) > 1 and noise_count < total_images - 1:
            score = silhouette_score(self.embeddings, self.labels, metric='cosine')
            print(f"Silhouette Score (Density Quality): {score:.4f}")
            
        if ground_truth_dict:
            print("\n=== GROUND TRUTH EVALUATION METRICS ===")
            # Match ground truth vectors ordered by the output paths
            y_true = []
            y_pred = self.labels
            
            for img_path in self.image_paths:
                y_true.append(ground_truth_dict.get(img_path.name, -2))
                
            # Filter out entries where ground truth wasn't provided
            y_true = np.array(y_true)
            valid_idx = y_true != -2
            
            if np.sum(valid_idx) > 0:
                ari = adjusted_rand_score(y_true[valid_idx], y_pred[valid_idx])
                v_measure = v_measure_score(y_true[valid_idx], y_pred[valid_idx])
                print(f"Adjusted Rand Index (ARI): {ari:.4f}  (1.0 is perfect matching)")
                print(f"V-Measure (Homogeneity & Completeness): {v_measure:.4f}")
            else:
                print("Ground truth dictionary provided but names did not match processed images.")


# --- Execution Example Blueprint ---
if __name__ == "__main__":
    # Define directories
    INPUT_DATASET_DIR = "./my_dataset" 
    OUTPUT_CLUSTER_DIR = "./clustered_output"
    
    # Optional: Mock Ground Truth for testing metric validation
    # Format: {"image_name.jpg": true_person_id}
    MOCK_GROUND_TRUTH = {
        "sample1.jpg": 0, "sample2.jpg": 0,
        "sample3.jpg": 1, "sample4.jpg": 1
    }

    # 1. Initialize System
    # Adjust 'eps' based on clustering density. Lower eps = stricter grouping.
    # Typical Cosine Distance ranges between 0.0 to 1.0. 0.35 - 0.50 is ideal for faces.
    system = FaceClusteringSystem(eps=0.45, min_samples=2)
    
    # 2. Extract Embeddings
    if not os.path.exists(INPUT_DATASET_DIR):
        print(f"Please create the directory '{INPUT_DATASET_DIR}' and populate it with images before running.")
    else:
        success = system.extract_embeddings(input_dir=INPUT_DATASET_DIR)
        
        if success:
            # 3. Perform Clustering
            system.cluster_faces()
            
            # 4. Save and Organize
            report_df = system.organize_output(output_dir=OUTPUT_CLUSTER_DIR)
            
            # 5. Evaluate Metrics
            system.evaluate_performance(report_df, ground_truth_dict=None) # Pass MOCK_GROUND_TRUTH to test metrics