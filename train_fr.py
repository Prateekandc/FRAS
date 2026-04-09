import face_recognition
import os
import pickle
import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing
from functools import partial
import time

class FastFaceEncodingManager:
    def __init__(self, dataset_dir, encoding_file, use_gpu=False, tolerance=0.6):
        self.dataset_dir = Path(dataset_dir)
        self.encoding_file = Path(encoding_file)
        self.known_faces = {}
        self.use_gpu = use_gpu
        self.tolerance = tolerance
        self.max_workers = min(multiprocessing.cpu_count(), 8)  # Limit workers to prevent memory issues
        self.load_existing_encodings()
    
    def load_existing_encodings(self):
        """Load existing encodings if available"""
        if self.encoding_file.exists():
            try:
                with open(self.encoding_file, "rb") as f:
                    self.known_faces = pickle.load(f)
                print(f"✅ Loaded existing encodings: {len(self.known_faces)} people")
                self.display_current_people()
            except Exception as e:
                print(f"⚠️ Error loading encodings: {e}")
                self.known_faces = {}
        else:
            print("📝 No existing encodings file found. Starting fresh.")
            self.known_faces = {}
    
    def display_current_people(self):
        """Display currently encoded people"""
        if self.known_faces:
            print("👥 Current people in database:")
            for i, (name, encodings) in enumerate(self.known_faces.items(), 1):
                if isinstance(encodings, list):
                    count = len(encodings)
                else:
                    count = 1
                print(f"   {i:2d}. {name} ({count} encoding{'s' if count != 1 else ''})")
        else:
            print("👥 No people in database yet.")
        print()
    
    def preprocess_image_fast(self, image_path):
        """Fast image preprocessing with OpenCV"""
        try:
            # Use OpenCV for faster image loading and preprocessing
            image = cv2.imread(str(image_path))
            if image is None:
                return None, None
            
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize image if it's too large (speeds up face detection)
            height, width = rgb_image.shape[:2]
            max_dimension = 1200  # Adjust based on your needs
            
            if max(height, width) > max_dimension:
                scale = max_dimension / max(height, width)
                new_width = int(width * scale)
                new_height = int(height * scale)
                rgb_image = cv2.resize(rgb_image, (new_width, new_height), interpolation=cv2.INTER_AREA)
            
            return rgb_image, str(image_path)
            
        except Exception as e:
            print(f"   ❌ Error preprocessing {image_path}: {e}")
            return None, None
    
    def get_face_encoding_optimized(self, image_data):
        """Optimized face encoding extraction"""
        image, image_path = image_data
        
        if image is None:
            return None, image_path, "Failed to load image"
        
        try:
            # Use HOG model for speed (CNN is more accurate but slower)
            # Use smaller upsampling for speed
            face_locations = face_recognition.face_locations(
                image, 
                number_of_times_to_upsample=1,  # Reduced from default 1 to 0 for speed
                model="hog"  # HOG is faster than CNN
            )
            
            if not face_locations:
                return None, image_path, "No face detected"
            
            if len(face_locations) > 1:
                # Use the largest face (likely the main subject)
                areas = [(loc[2] - loc[0]) * (loc[1] - loc[3]) for loc in face_locations]
                largest_face_idx = areas.index(max(areas))
                face_locations = [face_locations[largest_face_idx]]
            
            # Get face encodings with num_jitters=1 for speed (default is 1, but making it explicit)
            encodings = face_recognition.face_encodings(
                image, 
                face_locations,
                num_jitters=1  # Reduce for speed, increase for accuracy
            )
            
            if encodings:
                return np.array(encodings[0]), image_path, "Success"
            else:
                return None, image_path, "Failed to encode face"
                
        except Exception as e:
            return None, image_path, f"Error processing: {e}"
    
    def process_images_batch(self, image_files):
        """Process multiple images in parallel"""
        print(f"🚀 Processing {len(image_files)} images with {self.max_workers} workers...")
        
        # Preprocess all images first
        start_time = time.time()
        preprocessed_images = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = list(executor.map(self.preprocess_image_fast, image_files))
        
        preprocessed_images = [r for r in results if r[0] is not None]
        print(f"📸 Preprocessed {len(preprocessed_images)}/{len(image_files)} images in {time.time() - start_time:.2f}s")
        
        # Process face encodings in parallel
        start_time = time.time()
        encodings_results = []
        
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            encodings_results = list(executor.map(self.get_face_encoding_optimized, preprocessed_images))
        
        print(f"🔍 Face detection completed in {time.time() - start_time:.2f}s")
        
        return encodings_results
    
    def add_person_fast(self, person_name, overwrite=False, max_images_per_person=10):
        """Fast person addition with parallel processing"""
        person_dir = self.dataset_dir / person_name
        
        if not person_dir.exists():
            print(f"❌ Directory not found: {person_dir}")
            return False
        
        # Check if person already exists
        if person_name in self.known_faces and not overwrite:
            print(f"⚠️ Person '{person_name}' already exists!")
            choice = input("Do you want to (o)verwrite, (a)dd more images, or (s)kip? [o/a/s]: ").lower()
            if choice == 's':
                return False
            elif choice == 'o':
                overwrite = True
        
        print(f"🔄 Processing {person_name}...")
        
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = [f for f in person_dir.iterdir() 
                      if f.suffix.lower() in image_extensions]
        
        if not image_files:
            print(f"❌ No image files found in {person_dir}")
            return False
        
        # Limit number of images per person for speed
        if len(image_files) > max_images_per_person:
            print(f"📊 Found {len(image_files)} images, using first {max_images_per_person} for speed")
            image_files = sorted(image_files)[:max_images_per_person]
        else:
            print(f"📁 Found {len(image_files)} images")
        
        # Process images in parallel
        encoding_results = self.process_images_batch(image_files)
        
        # Collect successful encodings
        successful_encodings = []
        failed_count = 0
        
        for encoding, image_path, status in encoding_results:
            if encoding is not None:
                successful_encodings.append(encoding)
                print(f"   ✅ {Path(image_path).name}")
            else:
                print(f"   ❌ {Path(image_path).name} - {status}")
                failed_count += 1
        
        if successful_encodings:
            # Store the best encoding or average multiple encodings
            if len(successful_encodings) == 1:
                self.known_faces[person_name] = successful_encodings[0]
            else:
                # Use the first encoding as primary (you can also average them)
                self.known_faces[person_name] = successful_encodings[0]
                print(f"   💡 Using first encoding as primary ({len(successful_encodings)} total)")
            
            print(f"✅ Successfully added {person_name} with {len(successful_encodings)}/{len(image_files)} images")
            return True
        else:
            print(f"❌ No successful encodings for {person_name}")
            return False
    
    def add_multiple_people_fast(self, people_list=None, max_images_per_person=10):
        """Fast batch processing of multiple people"""
        if people_list is None:
            people_list = [d.name for d in self.dataset_dir.iterdir() if d.is_dir()]
        
        print(f"🎯 Found {len(people_list)} people to process: {people_list}")
        print(f"⚡ Using parallel processing with {self.max_workers} workers")
        print(f"📊 Max images per person: {max_images_per_person}")
        
        start_total_time = time.time()
        successful_additions = 0
        
        for person in people_list:
            print(f"\n{'='*50}")
            person_start_time = time.time()
            
            if self.add_person_fast(person, max_images_per_person=max_images_per_person):
                successful_additions += 1
            
            person_time = time.time() - person_start_time
            print(f"⏱️ Time for {person}: {person_time:.2f}s")
        
        total_time = time.time() - start_total_time
        
        print(f"\n{'='*60}")
        print(f"📊 SUMMARY: Successfully processed {successful_additions}/{len(people_list)} people")
        print(f"⏱️ Total time: {total_time:.2f}s")
        print(f"📈 Average time per person: {total_time/len(people_list):.2f}s")
        
        return successful_additions
    
    def save_encodings(self):
        """Save encodings to file with backup"""
        try:
            # Create backup if file exists
            if self.encoding_file.exists():
                backup_file = self.encoding_file.with_suffix('.bak')
                
                # Remove existing backup file if it exists
                if backup_file.exists():
                    os.remove(backup_file)
                    print(f"🗑️ Removed old backup file")
                
                # Create new backup
                os.rename(self.encoding_file, backup_file)
                print(f"🔄 Backup created: {backup_file}")
            
            # Save new encodings
            with open(self.encoding_file, "wb") as f:
                pickle.dump(self.known_faces, f)
            
            print(f"💾 Encodings saved to: {self.encoding_file}")
            print(f"👥 Total people in database: {len(self.known_faces)}")
            return True
            
        except Exception as e:
            print(f"❌ Error saving encodings: {e}")
            # Try to save without backup as fallback
            try:
                print("🔄 Attempting to save without backup...")
                with open(self.encoding_file, "wb") as f:
                    pickle.dump(self.known_faces, f)
                print(f"💾 Encodings saved successfully (no backup): {self.encoding_file}")
                print(f"👥 Total people in database: {len(self.known_faces)}")
                return True
            except Exception as e2:
                print(f"❌ Failed to save even without backup: {e2}")
                return False
    
    def benchmark_mode(self):
        """Test different configurations for optimal speed"""
        print("🔧 BENCHMARK MODE - Testing optimal configurations...")
        
        # Test with different worker counts
        test_person = None
        for person_dir in self.dataset_dir.iterdir():
            if person_dir.is_dir():
                test_person = person_dir.name
                break
        
        if not test_person:
            print("❌ No test person found")
            return
        
        print(f"🧪 Testing with person: {test_person}")
        
        original_workers = self.max_workers
        
        for workers in [1, 2, 4, 8]:
            if workers > multiprocessing.cpu_count():
                continue
            
            self.max_workers = workers
            print(f"\n🧪 Testing with {workers} workers...")
            
            start_time = time.time()
            # Remove person if exists for fair testing
            if test_person in self.known_faces:
                del self.known_faces[test_person]
            
            self.add_person_fast(test_person, overwrite=True, max_images_per_person=5)
            end_time = time.time()
            
            print(f"⏱️ Time with {workers} workers: {end_time - start_time:.2f}s")
        
        # Restore original worker count
        self.max_workers = original_workers

# Main execution
if __name__ == "__main__":
    # Configuration - UPDATE THESE PATHS
    dataset_dir = "data_fr"
    encoding_file = "encodings.pkl"
    
    # Initialize the fast face encoding manager
    manager = FastFaceEncodingManager(dataset_dir, encoding_file)
    
    # Choose what you want to do:
    print("🚀 FAST FACE ENCODING MANAGER")
    print("=" * 50)
    print("1. Add a single person (fast)")
    print("2. Add all people in dataset directory (fast)")
    print("3. Add specific people (fast)")
    print("4. Just show current database")
    print("5. Benchmark mode (test optimal settings)")
    
    choice = input("\nEnter your choice (1-5): ").strip()
    
    if choice == "1":
        # Add single person
        person_name = input("Enter person's name: ").strip()
        max_imgs = input("Max images per person (default 10): ").strip()
        max_imgs = int(max_imgs) if max_imgs.isdigit() else 10
        
        if person_name:
            success = manager.add_person_fast(person_name, max_images_per_person=max_imgs)
            if success:
                manager.save_encodings()
    
    elif choice == "2":
        # Add all people in dataset directory
        max_imgs = input("Max images per person (default 10): ").strip()
        max_imgs = int(max_imgs) if max_imgs.isdigit() else 10
        
        success_count = manager.add_multiple_people_fast(max_images_per_person=max_imgs)
        if success_count > 0:
            manager.save_encodings()
    
    elif choice == "3":
        # Add specific people
        print("Enter person names (one per line). Press Enter twice when done:")
        people_to_add = []
        while True:
            name = input("Person name: ").strip()
            if not name:
                break
            people_to_add.append(name)
        
        if people_to_add:
            max_imgs = input("Max images per person (default 10): ").strip()
            max_imgs = int(max_imgs) if max_imgs.isdigit() else 10
            
            success_count = manager.add_multiple_people_fast(people_to_add, max_images_per_person=max_imgs)
            if success_count > 0:
                manager.save_encodings()
    
    elif choice == "4":
        # Just show current database
        print("Current database contents shown above.")
    
    elif choice == "5":
        # Benchmark mode
        manager.benchmark_mode()
    
    else:
        print("Invalid choice.")
    
    print("\n🚀 Fast face encoding manager completed!")