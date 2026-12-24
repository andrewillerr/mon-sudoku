from Crypto.Cipher import DES, AES, PKCS1_OAEP
from Crypto.PublicKey import RSA
from Crypto.Util.Padding import pad, unpad
from Crypto.Random import get_random_bytes
import binascii

plaintext = b"Prommin Buaphan"

print("="*50)
print(f"[ข้อมูลต้นฉบับ] Plaintext: {plaintext.decode('utf-8')}")
print("="*50, "\n")

print("--- 1. DES Algorithm (Symmetric) ---")
des_key = get_random_bytes(8)
des_cipher_enc = DES.new(des_key, DES.MODE_CBC)
des_iv = des_cipher_enc.iv

padded_data_des = pad(plaintext, DES.block_size)
des_ciphertext = des_cipher_enc.encrypt(padded_data_des)
print(f"[*] ก่อนเข้ารหัส: {plaintext.decode('utf-8')}")
print(f"[*] หลังเข้ารหัส (Hex): {binascii.hexlify(des_ciphertext).decode('utf-8')}")

# ถอดรหัส
des_cipher_dec = DES.new(des_key, DES.MODE_CBC, des_iv)
des_decrypted = unpad(des_cipher_dec.decrypt(des_ciphertext), DES.block_size)
print(f"[*] หลังถอดรหัส: {des_decrypted.decode('utf-8')}\n")


print("--- 2. AES Algorithm - AES-256 (Symmetric) ---")
aes_key = get_random_bytes(32)
aes_cipher_enc = AES.new(aes_key, AES.MODE_CBC)
aes_iv = aes_cipher_enc.iv

padded_data_aes = pad(plaintext, AES.block_size)
aes_ciphertext = aes_cipher_enc.encrypt(padded_data_aes)
print(f"[*] ก่อนเข้ารหัส: {plaintext.decode('utf-8')}")
print(f"[*] หลังเข้ารหัส (Hex): {binascii.hexlify(aes_ciphertext).decode('utf-8')}")

# ถอดรหัส
aes_cipher_dec = AES.new(aes_key, AES.MODE_CBC, aes_iv)
aes_decrypted = unpad(aes_cipher_dec.decrypt(aes_ciphertext), AES.block_size)
print(f"[*] หลังถอดรหัส: {aes_decrypted.decode('utf-8')}\n")


print("--- 3. RSA Algorithm (Asymmetric) ---")
rsa_key = RSA.generate(2048)
private_key = rsa_key
public_key = rsa_key.publickey()

rsa_cipher_enc = PKCS1_OAEP.new(public_key)
rsa_ciphertext = rsa_cipher_enc.encrypt(plaintext)
print(f"[*] ก่อนเข้ารหัส: {plaintext.decode('utf-8')}")
print(f"[*] หลังเข้ารหัส (Hex): {binascii.hexlify(rsa_ciphertext).decode('utf-8')}")

rsa_cipher_dec = PKCS1_OAEP.new(private_key)
rsa_decrypted = rsa_cipher_dec.decrypt(rsa_ciphertext)
print(f"[*] หลังถอดรหัส: {rsa_decrypted.decode('utf-8')}\n")