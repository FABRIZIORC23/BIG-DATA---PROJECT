package com.example.edumanager

import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import com.example.edumanager.databinding.ActivityAsistenciasProfesorBinding

class AsistenciasProfesorActivity : AppCompatActivity() {

    private lateinit var binding: ActivityAsistenciasProfesorBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityAsistenciasProfesorBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Aquí luego pones la lógica de asistencias
    }
}
