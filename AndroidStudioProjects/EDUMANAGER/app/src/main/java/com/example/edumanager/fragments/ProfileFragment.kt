package com.example.edumanager.fragments

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.fragment.app.Fragment
import com.example.edumanager.data.FirebaseManager
import com.example.edumanager.databinding.FragmentProfileBinding
import com.google.firebase.firestore.FirebaseFirestore

class ProfileFragment : Fragment() {

    private var _binding: FragmentProfileBinding? = null
    private val binding get() = _binding!!
    private var imageUri: Uri? = null

    private val pickImage = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            imageUri = result.data?.data
            binding.imgProfile.setImageURI(imageUri)
        }
    }

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentProfileBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        loadUserProfile()
        loadGamificationStats()

        binding.btnUploadPhoto.setOnClickListener {
            val intent = Intent(Intent.ACTION_PICK)
            intent.type = "image/*"
            pickImage.launch(intent)
        }

        binding.btnSave.setOnClickListener {
            saveProfile()
        }

        binding.btnViewAchievements.setOnClickListener {
            // TODO: Open AchievementsActivity
            Toast.makeText(requireContext(), "Próximamente: Ver todos los logros", Toast.LENGTH_SHORT).show()
        }
    }

    private fun loadGamificationStats() {
        com.example.edumanager.utils.GamificationManager.getUserStats(
            onSuccess = { stats ->
                binding.tvLevel.text = stats.level.toString()
                binding.tvPoints.text = stats.totalPoints.toString()
                
                val progress = (stats.getProgressToNextLevel() * 100).toInt()
                binding.progressLevel.progress = progress
                
                val pointsToNext = stats.getPointsToNextLevel()
                binding.tvProgressText.text = "${stats.totalPoints} / ${stats.totalPoints + pointsToNext} pts para nivel ${stats.level + 1}"
            },
            onFailure = {
                // Show default values
            }
        )
    }

    private fun loadUserProfile() {
        val uid = FirebaseManager.getCurrentUser()?.uid ?: return
        FirebaseFirestore.getInstance().collection("users").document(uid).get()
            .addOnSuccessListener { document ->
                if (document.exists()) {
                    binding.etName.setText(document.getString("name"))
                    binding.etEmail.setText(document.getString("email"))
                    binding.etBio.setText(document.getString("bio"))
                    // Note: Image loading would require a library like Glide or Picasso
                    // For now we just handle the upload logic
                }
            }
    }

    private fun saveProfile() {
        val uid = FirebaseManager.getCurrentUser()?.uid ?: return
        val name = binding.etName.text.toString()
        val bio = binding.etBio.text.toString()

        if (imageUri != null) {
            FirebaseManager.uploadImage(imageUri!!, onSuccess = { url ->
                updateFirestore(uid, name, bio, url)
            }, onFailure = {
                Toast.makeText(context, "Error subiendo imagen: ${it.message}", Toast.LENGTH_SHORT).show()
            })
        } else {
            updateFirestore(uid, name, bio, null)
        }
    }

    private fun updateFirestore(uid: String, name: String, bio: String, photoUrl: String?) {
        val data = hashMapOf<String, Any>(
            "name" to name,
            "bio" to bio
        )
        if (photoUrl != null) {
            data["photoUrl"] = photoUrl
        }

        FirebaseFirestore.getInstance().collection("users").document(uid)
            .update(data)
            .addOnSuccessListener {
                Toast.makeText(context, "Perfil actualizado", Toast.LENGTH_SHORT).show()
            }
            .addOnFailureListener {
                Toast.makeText(context, "Error al actualizar: ${it.message}", Toast.LENGTH_SHORT).show()
            }
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }
}
