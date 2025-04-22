<script>
import axios from 'axios';
import "bootstrap/dist/css/bootstrap.min.css";
import "bootstrap/dist/js/bootstrap.bundle.min";

export default {
  data() {
    return {
      branches: [],
      years: [],
      selectedBranch: '',
      selectedYear: '',
      message: '',
      relevantCourses: null,
      yearOrder: ['FY', 'SY', 'TY', 'BTech'],
      typeOrder: ['CP', 'EL', 'Coursera', 'NPTEL'],
    };
  },
  methods: {
    fetchYears() {
      if (this.selectedBranch) {
        axios.post('http://127.0.0.1:5001/get_years', { branch: this.selectedBranch })
          .then(response => {
            this.years = response.data;
          })
          .catch(error => {
            console.error('Error fetching years:', error);
          });
      }
    },
    submitForm() {
      const payload = {
        branch: this.selectedBranch,
        year: this.selectedYear,
        message: this.message,
      };

      axios.post('http://127.0.0.1:5001/get_response', payload, {
        headers: {
          'Content-Type': 'application/json'
        }
      })
        .then(response => {
          this.relevantCourses = {};

          this.typeOrder.forEach(type => {
            if (response.data.relevant_courses[type]) {
              if (type === 'Coursera') {
                // Collect all courses for Coursera in a single array
                this.relevantCourses[type] = response.data.relevant_courses[type] || []
              } else if (type === 'NPTEL') {
                // Special handling for NPTEL
                this.relevantCourses[type] = response.data.relevant_courses[type] || []
              } else {
                // Standard handling for other types
                this.relevantCourses[type] = this.yearOrder.map(year => ({
                  year,
                  courses: response.data.relevant_courses[type][year] || []
                }));
              }
            }
          });

          console.log(this.relevantCourses['CP']);
        })
        .catch(error => {
          console.error('Error submitting form:', error);
        });
    },
    getCardClass(year) {
      const currentIndex = this.yearOrder.indexOf(this.selectedYear);
      const yearIndex = this.yearOrder.indexOf(year);

      if (yearIndex < currentIndex) return 'bg-success text-white';
      if (yearIndex === currentIndex) return 'bg-warning';
      return 'bg-light';
    }
  },
  created() {
    axios.get('http://127.0.0.1:5001/')
      .then(response => {
        this.branches = response.data.branches;
      })
      .catch(error => {
        console.error('Error fetching branches:', error);
      });
  }
};
</script>

<template>
  <div id="app" class="container mt-5">
    <h1 class="text-center text-primary mb-4">Course Recommendations</h1>

    <form @submit.prevent="submitForm" class="card p-4 shadow">
      <div class="mb-3">
        <label for="branch" class="form-label">Select Branch:</label>
        <select 
          v-model="selectedBranch" 
          @change="fetchYears" 
          class="form-select">
          <option value="">--Select Branch--</option>
          <option v-for="branch in branches" :key="branch" :value="branch">
            {{ branch }}
          </option>
        </select>
      </div>

      <div class="mb-3">
        <label for="year" class="form-label">Select Year:</label>
        <select 
          v-model="selectedYear" 
          class="form-select">
          <option value="">--Select Year--</option>
          <option v-for="year in years" :key="year" :value="year">
            {{ year }}
          </option>
        </select>
      </div>

      <div class="mb-3">
        <label for="message" class="form-label">Aspiration:</label>
        <textarea 
          v-model="message" 
          class="form-control" 
          placeholder="What is your aspiration?" 
          required>
        </textarea>
      </div>

      <button type="submit" class="btn btn-primary w-100">Submit</button>
    </form>

    <div v-if="relevantCourses" class="mt-5">
      <div v-for="type in typeOrder" :key="type" class="mb-4">
        <h2 class="text-secondary">{{ type }}</h2>
        <div v-if="type === 'Coursera' || type === 'NPTEL'" class="card shadow-sm">
          <div class="card-body">
            <h5 class="card-title">Recommended Courses</h5>
            <ul class="list-group list-group-flush">
              <li 
                v-for="course in relevantCourses[type]" 
                :key="course" 
                class="list-group-item">
                {{ course }}
              </li>
            </ul>
          </div>
        </div>
        <div v-else class="row">
          <div 
            v-for="yearData in relevantCourses[type]" 
            :key="yearData.year" 
            class="col-md-3 col-sm-6 mb-3">
            <div class="card shadow-sm" :class="getCardClass(yearData.year)">
              <div class="card-body">
                <h5 class="card-title">{{ yearData.year }}</h5>
                <ul class="list-group list-group-flush">
                  <li 
                    v-for="course in yearData.courses" 
                    :key="course" 
                    class="list-group-item">
                    {{ course }}
                  </li>
                </ul>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
h1 {
  font-size: 2rem;
  font-weight: bold;
}

.card {
  background-color: #f8f9fa;
}

.card-title {
  font-weight: bold;
}

.list-group-item {
  font-size: 0.9rem;
}
</style>
