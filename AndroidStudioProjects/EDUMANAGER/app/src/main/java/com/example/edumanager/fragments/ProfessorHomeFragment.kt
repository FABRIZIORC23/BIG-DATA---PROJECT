package com.example.edumanager.fragments

import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.LinearLayout
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import androidx.viewpager2.widget.ViewPager2
import com.example.edumanager.R
import com.example.edumanager.adapters.ImageCarouselAdapter
import com.example.edumanager.databinding.FragmentProfessorHomeBinding

class ProfessorHomeFragment : Fragment() {

    private var _binding: FragmentProfessorHomeBinding? = null
    private val binding get() = _binding!!
    
    private val carouselHandler = Handler(Looper.getMainLooper())
    private var currentPage = 0
    private val carouselImages = listOf(
        R.drawable.prof_carousel_1,
        R.drawable.prof_carousel_2,
        R.drawable.prof_carousel_3
    )

    private val carouselRunnable = object : Runnable {
        override fun run() {
            if (currentPage == carouselImages.size) {
                currentPage = 0
            }
            binding.carouselViewPager.setCurrentItem(currentPage++, true)
            carouselHandler.postDelayed(this, 2000)
        }
    }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentProfessorHomeBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        setupCarousel()
        setupQuickAccessCards()
    }

    private fun setupCarousel() {
        val adapter = ImageCarouselAdapter(carouselImages)
        binding.carouselViewPager.adapter = adapter

        setupIndicators()
        setCurrentIndicator(0)

        binding.carouselViewPager.registerOnPageChangeCallback(object : ViewPager2.OnPageChangeCallback() {
            override fun onPageSelected(position: Int) {
                super.onPageSelected(position)
                setCurrentIndicator(position)
            }
        })
    }

    private fun setupIndicators() {
        val indicators = arrayOfNulls<ImageView>(carouselImages.size)
        val layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        )
        layoutParams.setMargins(8, 0, 8, 0)

        for (i in indicators.indices) {
            indicators[i] = ImageView(requireContext())
            indicators[i]?.setImageDrawable(
                ContextCompat.getDrawable(requireContext(), R.drawable.ic_indicator_inactive)
            )
            indicators[i]?.layoutParams = layoutParams
            binding.carouselIndicators.addView(indicators[i])
        }
    }

    private fun setCurrentIndicator(index: Int) {
        val childCount = binding.carouselIndicators.childCount
        for (i in 0 until childCount) {
            val imageView = binding.carouselIndicators.getChildAt(i) as ImageView
            if (i == index) {
                imageView.setImageDrawable(
                    ContextCompat.getDrawable(requireContext(), R.drawable.ic_indicator_active)
                )
            } else {
                imageView.setImageDrawable(
                    ContextCompat.getDrawable(requireContext(), R.drawable.ic_indicator_inactive)
                )
            }
        }
    }

    private fun setupQuickAccessCards() {
        binding.cardSchedule.setOnClickListener {
            loadFragment(ScheduleFragment())
        }

        binding.cardAttendance.setOnClickListener {
            loadFragment(AttendanceFragment())
        }

        binding.cardMap.setOnClickListener {
            loadFragment(MapFragment())
        }

        binding.cardUniversities.setOnClickListener {
            loadFragment(UniversitiesFragment())
        }
    }

    private fun loadFragment(fragment: Fragment) {
        parentFragmentManager.beginTransaction()
            .replace(R.id.fragment_container, fragment)
            .addToBackStack(null)
            .commit()
    }

    override fun onResume() {
        super.onResume()
        carouselHandler.postDelayed(carouselRunnable, 2000)
    }

    override fun onPause() {
        super.onPause()
        carouselHandler.removeCallbacks(carouselRunnable)
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }
}
