package com.example.edumanager

import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.View
import android.widget.ImageView
import android.widget.LinearLayout
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import androidx.viewpager2.widget.ViewPager2
import com.example.edumanager.adapters.ImageCarouselAdapter
import com.example.edumanager.databinding.ActivityDashboardEstudianteBinding
import com.example.edumanager.fragments.*

class DashboardEstudianteActivity : AppCompatActivity() {

    private lateinit var binding: ActivityDashboardEstudianteBinding
    private val carouselHandler = Handler(Looper.getMainLooper())
    private var currentPage = 0
    private val carouselImages = listOf(
        R.drawable.carousel_1,
        R.drawable.carousel_2,
        R.drawable.carousel_3
    )

    private val carouselRunnable = object : Runnable {
        override fun run() {
            if (currentPage == carouselImages.size) {
                currentPage = 0
            }
            binding.carouselViewPager.setCurrentItem(currentPage++, true)
            carouselHandler.postDelayed(this, 2000) // 2 seconds
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityDashboardEstudianteBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setupCarousel()
        setupNavigation()

        // Load default fragment
        if (savedInstanceState == null) {
            loadFragment(CourseListFragment())
            binding.bottomNavigation.selectedItemId = R.id.nav_courses
        }
    }

    private fun setupCarousel() {
        val adapter = ImageCarouselAdapter(carouselImages)
        binding.carouselViewPager.adapter = adapter

        // Setup indicators
        setupIndicators(carouselImages.size)
        setCurrentIndicator(0)

        binding.carouselViewPager.registerOnPageChangeCallback(object : ViewPager2.OnPageChangeCallback() {
            override fun onPageSelected(position: Int) {
                super.onPageSelected(position)
                setCurrentIndicator(position)
                currentPage = position
            }
        })

        // Start auto-rotation
        carouselHandler.postDelayed(carouselRunnable, 2000)
    }

    private fun setupIndicators(count: Int) {
        val indicators = arrayOfNulls<ImageView>(count)
        val layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        )
        layoutParams.setMargins(8, 0, 8, 0)

        for (i in indicators.indices) {
            indicators[i] = ImageView(this)
            indicators[i]?.setImageDrawable(
                ContextCompat.getDrawable(this, R.drawable.ic_indicator_inactive)
            )
            indicators[i]?.layoutParams = layoutParams
            binding.carouselIndicators.addView(indicators[i])
        }
    }

    private fun setCurrentIndicator(position: Int) {
        val childCount = binding.carouselIndicators.childCount
        for (i in 0 until childCount) {
            val imageView = binding.carouselIndicators.getChildAt(i) as ImageView
            if (i == position) {
                imageView.setImageDrawable(
                    ContextCompat.getDrawable(this, R.drawable.ic_indicator_active)
                )
            } else {
                imageView.setImageDrawable(
                    ContextCompat.getDrawable(this, R.drawable.ic_indicator_inactive)
                )
            }
        }
    }

    private fun setupNavigation() {
        binding.bottomNavigation.setOnItemSelectedListener { item ->
            when (item.itemId) {
                R.id.nav_courses -> {
                    loadFragment(CourseListFragment())
                    true
                }
                R.id.nav_assignments -> {
                    loadFragment(AssignmentsFragment())
                    true
                }
                R.id.nav_weeks -> {
                    loadFragment(WeeksFragment())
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

    override fun onPause() {
        super.onPause()
        carouselHandler.removeCallbacks(carouselRunnable)
    }

    override fun onResume() {
        super.onResume()
        carouselHandler.postDelayed(carouselRunnable, 2000)
    }

    override fun onDestroy() {
        super.onDestroy()
        carouselHandler.removeCallbacks(carouselRunnable)
    }
}
