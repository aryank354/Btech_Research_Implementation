import cv2
import numpy as np
import hashlib
import random
import os

print("--- Ultra High-Res Self-Recovery System (DLSBM v4) ---")
print("--- [Feature Added: Anti-Copy-Move Protection] ---")

# --- CONFIGURATION ---
BLOCK_SIZE = 4   # 4x4 Blocks
KEY = 9999       # Secret key

def get_random_mapping(total_blocks, key):
    """Generates the secret partner map."""
    np.random.seed(key)
    indices = np.arange(total_blocks)
    np.random.shuffle(indices)
    return indices

def get_location_dependent_hash(flat_block, block_index):
    """
    Generates a hash that binds content to its location.
    Hash = MD5( Pixel_Data + Block_Index )
    """
    data = flat_block.tobytes()
    # Bind the Block Index to the data so moving the block breaks the hash
    index_bytes = int(block_index).to_bytes(4, byteorder='big')
    
    full_hash = hashlib.md5(data + index_bytes).hexdigest()
    hash_int = int(full_hash[:3], 16) 
    return f"{hash_int:012b}"

def embed(image_path, output_path):
    print(f"Embedding: {image_path}...")
    img = cv2.imread(image_path)
    if img is None:
        print(f"ERROR: Image '{image_path}' not found.")
        return False
        
    h, w, c = img.shape
    h = (h // BLOCK_SIZE) * BLOCK_SIZE
    w = (w // BLOCK_SIZE) * BLOCK_SIZE
    img = img[:h, :w]
    
    watermarked_img = img.copy()
    total_blocks = (h // BLOCK_SIZE) * (w // BLOCK_SIZE)
    mapping = get_random_mapping(total_blocks, KEY)
    
    for channel_id in range(3):
        channel = watermarked_img[:, :, channel_id]
        blocks = []
        recovery_bits_list = []
        
        # --- PASS 1: Prepare Data ---
        for i in range(0, h, BLOCK_SIZE):
            for j in range(0, w, BLOCK_SIZE):
                block = channel[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE]
                clean_block = (block & 0xFC) 
                blocks.append(clean_block)
                
                avg_val = int(np.mean(clean_block))
                recovery_bits_list.append(f"{avg_val:08b}")

        # --- PASS 2: Embed Data ---
        idx = 0
        for i in range(0, h, BLOCK_SIZE):
            for j in range(0, w, BLOCK_SIZE):
                current_block = blocks[idx]
                
                # 1. Location-Dependent Hash (Fixes Copy-Move)
                auth_payload = get_location_dependent_hash(current_block.flatten(), idx)
                
                # 2. Partner's Backup
                partner_idx = mapping[idx]
                recovery_payload = recovery_bits_list[partner_idx]
                
                full_payload = auth_payload + recovery_payload
                
                flat = current_block.flatten()
                bit_idx = 0
                for k in range(10):
                    b1 = int(full_payload[bit_idx])
                    b2 = int(full_payload[bit_idx+1])
                    flat[k] = flat[k] | (b2 << 1) | b1
                    bit_idx += 2
                
                channel[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE] = flat.reshape(BLOCK_SIZE, BLOCK_SIZE)
                idx += 1
                
        watermarked_img[:, :, channel_id] = channel

    cv2.imwrite(output_path, watermarked_img)
    print(f"Protected image saved to: {output_path}")
    return True

def recover(image_path, output_path):
    print(f"Recovering: {image_path}...")
    img = cv2.imread(image_path)
    if img is None: return
    
    h, w, c = img.shape
    total_blocks = (h // BLOCK_SIZE) * (w // BLOCK_SIZE)
    mapping = get_random_mapping(total_blocks, KEY)
    
    recovered_img = img.copy()
    tamper_map = np.zeros((h, w), dtype=np.uint8)
    dead_blocks_mask = np.zeros((h, w), dtype=np.uint8)

    for channel_id in range(3):
        channel = img[:, :, channel_id]
        rec_channel = recovered_img[:, :, channel_id]
        
        extracted_auth = []
        extracted_recovery = []
        calculated_hashes = []
        
        idx = 0
        for i in range(0, h, BLOCK_SIZE):
            for j in range(0, w, BLOCK_SIZE):
                block = channel[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE]
                flat = block.flatten()
                
                payload = ""
                for k in range(10):
                    val = flat[k]
                    b1 = val & 1
                    b2 = (val >> 1) & 1
                    payload += str(b1) + str(b2)
                
                extracted_auth.append(payload[:12])
                extracted_recovery.append(int(payload[12:], 2))
                
                clean_block = (block & 0xFC)
                # Recalculate Hash using the Index (idx)
                calculated_hashes.append(get_location_dependent_hash(clean_block.flatten(), idx))
                idx += 1

        # --- PASS 2: Detect & Restore ---
        idx = 0
        for i in range(0, h, BLOCK_SIZE):
            for j in range(0, w, BLOCK_SIZE):
                
                if calculated_hashes[idx] != extracted_auth[idx]:
                    tamper_map[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE] = 255
                    
                    provider_idx = np.where(mapping == idx)[0][0]
                    backup_val = extracted_recovery[provider_idx]
                    
                    if backup_val == 0:
                        dead_blocks_mask[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE] = 255
                    else:
                        rec_channel[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE] = backup_val
                
                idx += 1
        
        recovered_img[:, :, channel_id] = rec_channel

    # --- PASS 3: High-Res Inpainting ---
    if np.sum(dead_blocks_mask) > 0:
        kernel = np.ones((3,3), np.uint8)
        dilated_mask = cv2.dilate(dead_blocks_mask, kernel, iterations=1)
        recovered_img = cv2.inpaint(recovered_img, dilated_mask, 3, cv2.INPAINT_TELEA)

    cv2.imwrite("final_tamper_map.png", tamper_map)
    cv2.imwrite(output_path, recovered_img)
    print(f"Success! Result saved to: {output_path}")

if __name__ == "__main__":
    INPUT_FILE = "4.1.04.tiff"
    WATERMARKED_FILE = "protected_v4.png"
    ATTACKED_FILE = "attacked_v4.png"
    RECOVERED_FILE = "recovered_v4.png"
    
    if embed(INPUT_FILE, WATERMARKED_FILE):
        print(f"\n[READY FOR ATTACK]")
        print(f"1. Open '{WATERMARKED_FILE}'")
        print(f"2. Perform COPY-MOVE forgery (Copy one part, paste over another)")
        print(f"3. Save as '{ATTACKED_FILE}'")
        
        if os.path.exists(ATTACKED_FILE):
            print(f"Found '{ATTACKED_FILE}'. Recovering...")
            recover(ATTACKED_FILE, RECOVERED_FILE)
        else:
            print("Run this script again after creating the attacked file.")