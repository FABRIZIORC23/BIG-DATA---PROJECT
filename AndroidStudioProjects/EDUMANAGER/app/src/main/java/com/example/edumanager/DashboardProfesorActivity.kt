package com.example.edumanager

import android.content.Intent
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.fragment.app.Fragment
import com.example.edumanager.databinding.ActivityDashboardProfesorBinding
import com.example.edumanager.fragments.*

class DashboardProfesorActivity : AppCompatActivity() {

    private lateinit var binding: ActivityDashboardProfesorBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityDashboardProfesorBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Load default fragment (Home)
        if (savedInstanceState == null) {
            loadFragment(ProfessorHomeFragment())
        }

        // Setup bottom navigation
        binding.bottomNavigation.setOnItemSelectedListener { item ->
            when (item.itemId) {
                R.id.nav_home -> {
                    loadFragment(ProfessorHomeFragment())
                    true
                }
                R.id.nav_courses -> {
                    loadFragment(ProfessorCoursesFragment())
                    true
                }
                R.id.nav_students -> {
                    loadFragment(StudentListFragment())
                    true
                }
                R.id.nav_profile -> {
                    loadFragment(ProfileFragment())
                    true
                }
                R.id.nav_settings -> {
                    startActivity(Intent(this, SettingsActivity::class.java))
                    true
                }
                else -> false
            }
        }
    }

    private fun loadFragment(fragment: Fragment) {
        supportFragmentManager.beginTransaction()
            .replace(R.id.fragment_container, fragment)
            .commit()
    }

    override fun onBackPressed() {
        val currentFragment = supportFragmentManager.findFragmentById(R.id.fragment_container)
        if (currentFragment is ProfessorHomeFragment) {
            super.onBackPressed()
        } else {
            // Go back to home
            binding.bottomNavigation.selectedItemId = R.id.nav_home
        }
    }
}