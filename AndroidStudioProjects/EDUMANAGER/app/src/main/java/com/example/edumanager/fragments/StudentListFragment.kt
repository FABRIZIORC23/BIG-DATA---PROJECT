package com.example.edumanager.fragments

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.LinearLayoutManager
import com.example.edumanager.adapters.StudentAdapter
import com.example.edumanager.data.FirebaseManager
import com.example.edumanager.databinding.FragmentStudentListBinding

class StudentListFragment : Fragment() {

    private var _binding: FragmentStudentListBinding? = null
    private val binding get() = _binding!!

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentStudentListBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        binding.rvStudents.layoutManager = LinearLayoutManager(context)
        loadStudents()
    }

    private fun loadStudents() {
        binding.progressBar.visibility = View.VISIBLE
        FirebaseManager.getStudents(
            onSuccess = { students ->
                binding.progressBar.visibility = View.GONE
                if (students.isEmpty()) {
                    Toast.makeText(context, "No hay estudiantes registrados", Toast.LENGTH_SHORT).show()
                } else {
                    binding.rvStudents.adapter = StudentAdapter(students)
                }
            },
            onFailure = {
                binding.progressBar.visibility = View.GONE
                Toast.makeText(context, "Error cargando estudiantes: ${it.message}", Toast.LENGTH_SHORT).show()
            }
        )
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }
}
