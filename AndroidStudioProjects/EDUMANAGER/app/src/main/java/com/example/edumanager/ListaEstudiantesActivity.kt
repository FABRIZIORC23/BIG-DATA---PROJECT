package com.example.edumanager

import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import com.example.edumanager.databinding.ActivityListaEstudiantesBinding

class ListaEstudiantesActivity : AppCompatActivity() {

    private lateinit var binding: ActivityListaEstudiantesBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityListaEstudiantesBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Aquí luego pones tu lógica de estudiantes
    }
}
